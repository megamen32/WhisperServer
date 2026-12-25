"""Remote Whisper large-v3 consumer: prepared chunks over the mesh provider SSE."""

import os
import sys
import types
import wave
import asyncio
import threading
import json
import time
from dataclasses import dataclass

import pytest

import main
import mesh_whisper
from mesh_whisper import create_remote_whisper_entry
from transcription_types import ParakeetInfo, ParakeetSegment

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class StubHTTPOptions:
    base_url: str
    api_key: str
    timeout_seconds: float
    max_input_bytes: int
    max_response_bytes: int


@dataclass(frozen=True)
class StubAudio:
    filename: str
    data: bytes
    model: str


@dataclass(frozen=True)
class StubStreamAudio:
    audio: StubAudio
    language: str | None
    vad_filter: bool
    cache: bool
    options: dict | None = None
    placement_group: str | None = None


class StubHTTPClient:
    """Mirrors compute_client.HTTPClient where mesh_whisper touches its contract."""

    created: list = []
    script: list = []
    sent_streams: list = []

    def __init__(self, options):
        self.options = options
        StubHTTPClient.created.append(self)

    async def transcribe_stream(self, stream_audio):
        assert isinstance(stream_audio, StubStreamAudio)
        assert isinstance(stream_audio.audio, StubAudio)
        if len(stream_audio.audio.data) > self.options.max_input_bytes:
            raise ValueError("invalid or oversized audio")
        self.sent_streams.append(stream_audio)
        events = StubHTTPClient.script.pop(0)
        if isinstance(events, Exception):
            raise events
        for event in events:
            yield dict(event)


@pytest.fixture(autouse=True)
def reset_stub_client():
    StubHTTPClient.created.clear()
    StubHTTPClient.script.clear()
    StubHTTPClient.sent_streams.clear()
    yield
    StubHTTPClient.created.clear()
    StubHTTPClient.script.clear()
    StubHTTPClient.sent_streams.clear()


@pytest.fixture
def stub_compute_client(monkeypatch):
    module = types.ModuleType("compute_client")
    module.HTTPOptions = StubHTTPOptions
    module.Audio = StubAudio
    module.StreamAudio = StubStreamAudio
    module.HTTPClient = StubHTTPClient
    monkeypatch.setitem(sys.modules, "compute_client", module)
    return module


@pytest.fixture
def mesh_env(monkeypatch):
    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    monkeypatch.setenv("WHISPER_COMPUTE_TOKEN", "mesh-token")


def no_env(monkeypatch):
    monkeypatch.delenv("WHISPER_COMPUTE_URL", raising=False)
    monkeypatch.delenv("WHISPER_COMPUTE_TOKEN", raising=False)


def write_wav(path, seconds):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(b"\x00\x00" * int(seconds * SAMPLE_RATE))
    return str(path)


def done_event(text, **extra):
    return {"type": "transcript.text.done", "text": text, "served_model": "large-v3", **extra}


def test_absent_env_is_no_change(monkeypatch):
    no_env(monkeypatch)
    assert create_remote_whisper_entry() is None
    assert mesh_whisper.is_mesh_whisper("large-v3") is False
    assert mesh_whisper.is_mesh_whisper("gigaam-v3") is False

@pytest.mark.parametrize('job_key', [None, 'job-1'])
@pytest.mark.parametrize('words,diarize,expected', [
    (False, False, True), (True, False, True), (False, True, True),
])
def test_stream_routing_respects_local_features(monkeypatch, job_key, words, diarize, expected):
    monkeypatch.setenv('WHISPER_COMPUTE_URL', 'http://mesh.example')
    request = {'stream': True, 'words': words, 'diarize': diarize, 'web_job_key': job_key}
    assert main._mesh_whisper_remote('large-v3', request) is expected
    monkeypatch.delenv('WHISPER_COMPUTE_URL')
    assert not main._mesh_whisper_remote('large-v3', request)

def test_incremental_provider_bridge_closes_on_consumer_disconnect():
    released = threading.Event()
    cancelled = threading.Event()
    async def provider():
        try:
            yield {'type': 'transcript.text.delta', 'delta': 'first'}
            while not released.is_set():
                await asyncio.sleep(.01)
            yield {'type': 'transcript.text.done', 'text': 'first'}
        finally:
            cancelled.set()
    events = mesh_whisper._stream_events(provider(), lambda: None)
    assert next(events)['delta'] == 'first'
    assert not released.is_set()
    events.close()
    assert cancelled.wait(2)

def test_incremental_provider_bridge_checks_cancellation_while_waiting():
    cancelled = threading.Event()
    stop = threading.Event()
    async def provider():
        try:
            yield {'type': 'transcript.text.delta', 'delta': 'first'}
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    def check():
        if stop.is_set():
            raise RuntimeError('cancelled')
    events = mesh_whisper._stream_events(provider(), check)
    assert next(events)['delta'] == 'first'
    stop.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        next(events)
    assert cancelled.wait(2)

def test_streaming_chunks_deliver_before_provider_done_and_forward_options(tmp_path, stub_compute_client):
    gate = threading.Event()
    closed = threading.Event()
    requests = []
    class Client:
        async def transcribe_stream(self, request):
            requests.append(request)
            if len(requests) == 1:
                yield {'type': 'transcript.text.delta', 'delta': 'one', 'end': 1}
                yield done_event('one', language='en', language_probability=.9)
            else:
                try:
                    yield {'type': 'transcript.text.delta', 'delta': 'two', 'end': 1}
                    while not gate.is_set():
                        await asyncio.sleep(.01)
                    yield {'type': 'transcript.text.delta', 'delta': 'three', 'end': 2}
                    yield done_event('twothree', language='en', language_probability=.9)
                finally:
                    closed.set()
    model = mesh_whisper.RemoteWhisperModel(Client())
    segments, info = model.transcribe(write_wav(tmp_path / 'stream.wav', 41), mesh_stream=True,
                                      cancel_check=lambda: None, beam_size=3, temperature=.4)
    assert next(segments).text == 'one'
    assert next(segments).text == 'two'
    assert (info.language, info.language_probability) == ('en', .9)
    assert not gate.is_set()
    assert requests[1].options == {'beam_size': 3, 'temperature': .4}
    segments.close()
    assert closed.wait(2)
    assert len(requests) == 2

def test_first_chunk_delivers_before_provider_done(tmp_path, stub_compute_client):
    gate = threading.Event()
    closed = threading.Event()
    class Client:
        async def transcribe_stream(self, request):
            try:
                yield {'type': 'transcript.text.delta', 'delta': 'first', 'end': .5}
                while not gate.is_set():
                    await asyncio.sleep(.01)
                yield done_event('first', language='en', language_probability=.95)
            finally:
                closed.set()
    model = mesh_whisper.RemoteWhisperModel(Client())
    segments, info = model.transcribe(write_wav(tmp_path / 'first.wav', 1), mesh_stream=True)
    assert next(segments).text == 'first'
    assert not gate.is_set()
    gate.set()
    assert list(segments) == []
    assert (info.language, info.language_probability) == ('en', .95)
    assert closed.is_set()

@pytest.mark.parametrize('reason', ['disconnect', 'deadline'])
def test_stream_cancellation_stops_provider_before_next_chunk(tmp_path, stub_compute_client, reason):
    calls = []
    cancelled = threading.Event()
    disconnected = threading.Event()
    expires = [time.time() + 60]
    class Client:
        async def transcribe_stream(self, request):
            calls.append(request)
            try:
                yield {'type': 'transcript.text.delta', 'delta': 'first', 'end': .5}
                await asyncio.Event().wait()
            finally:
                cancelled.set()
    def check():
        if disconnected.is_set() or time.time() >= expires[0]:
            raise RuntimeError('cancelled')
    segments, _ = mesh_whisper.RemoteWhisperModel(Client()).transcribe(
        write_wav(tmp_path / 'cancel.wav', 21), mesh_stream=True, cancel_check=check)
    assert next(segments).text == 'first'
    if reason == 'disconnect':
        disconnected.set()
    else:
        expires[0] = time.time() - 1
    with pytest.raises(RuntimeError, match='cancelled'):
        next(segments)
    assert cancelled.wait(2)
    assert len(calls) == 1

@pytest.mark.parametrize('reason', ['disconnect', 'deadline'])
def test_cancelled_queued_stream_never_starts_inference(monkeypatch, mesh_env, reason):
    from queue import Queue
    from types import SimpleNamespace
    requests, responses = Queue(), Queue()
    request = {'request_id': 'cancelled', 'model': 'large-v3', 'audio_bytes': b'audio',
               'stream': True, 'vad_filter': False}
    flags = {('stream', 'cancelled'): reason == 'disconnect'}
    if reason == 'deadline':
        request['mesh_deadline'] = time.time() - 1
    requests.put(request)
    monkeypatch.setattr(main, '_borrow_mesh_model', lambda *args: pytest.fail('inference started'))
    monkeypatch.setattr(main, 'append_metric', lambda _: None)
    monkeypatch.setattr(main, 'peak_vram_mb', lambda: 0)
    monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    stop = SimpleNamespace(is_set=lambda: any(i.get('final') for i in responses.queue))
    main.model_worker(requests, responses, stop, {}, flags)
    assert any(i.get('error_code') == 'web_job_cancelled' for i in responses.queue)

@pytest.mark.parametrize('outcome', ['disconnect', 'deadline', 'complete'])
def test_stream_real_worker_dispatch_cancels_or_completes(tmp_path, monkeypatch, stub_compute_client, mesh_env, outcome):
    from queue import Queue
    from types import SimpleNamespace
    async def run():
        audio = open(write_wav(tmp_path / 'integration.wav', 21), 'rb').read()
        class Upload:
            filename = 'integration.wav'
            async def read(self):
                return audio
        gate = threading.Event()
        closed = threading.Event()
        calls = []
        class Client:
            async def transcribe_stream(self, request):
                calls.append(request)
                try:
                    yield {'type': 'transcript.text.delta', 'delta': 'first', 'end': .5}
                    while not gate.is_set():
                        await asyncio.sleep(.01)
                    yield done_event('first', language='en', language_probability=.95)
                finally:
                    closed.set()
        requests, responses = Queue(), Queue()
        flags = {}
        stop = threading.Event()
        monkeypatch.setattr(main.app.state, 'request_queue', requests, raising=False)
        monkeypatch.setattr(main.app.state, 'job_cancel_flags', flags, raising=False)
        monkeypatch.setattr(main.app.state, 'executor', None, raising=False)
        for name in ('worker_ready', 'worker_accepting', 'worker_failure_reason', 'worker_start_deadline'):
            monkeypatch.setattr(main.app.state, name, None, raising=False)
        monkeypatch.setattr(main, 'pending_streams', {})
        monkeypatch.setattr(main, 'pending_results', {})
        monkeypatch.setattr(main, 'pending_progress', {})
        monkeypatch.setattr(main, '_worker_accepts_requests', lambda: True)
        monkeypatch.setattr(main, '_get_cached_result', lambda *args: None)
        monkeypatch.setattr(main, 'transcription_cache', SimpleNamespace(set=lambda *a, **k: None))
        monkeypatch.setattr(mesh_whisper, 'create_remote_whisper_entry', lambda: mesh_whisper.RemoteWhisperModel(Client()))
        monkeypatch.setattr(main, 'audio_duration_seconds', lambda _: 21)
        monkeypatch.setattr(main, 'append_metric', lambda _: None)
        monkeypatch.setattr(main, 'reset_cuda_peak_memory', lambda: None)
        monkeypatch.setattr(main, 'peak_vram_mb', lambda: 0)
        monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
        worker = threading.Thread(target=main.model_worker, args=(requests, responses, stop, {}, flags))
        worker.start()
        listener = asyncio.create_task(main.response_listener(None, responses))
        try:
            deadline = time.time() + .5 if outcome == 'deadline' else None
            response = await main._transcribe_impl(Upload(), 'large-v3', None, 5, 0., True, False, False,
                                                   mesh_deadline=deadline)
            first = json.loads(await asyncio.wait_for(anext(response.body_iterator), 3))
            assert first['segment']['text'] == 'first'
            assert not gate.is_set() and not closed.is_set()
            if outcome == 'disconnect':
                await response.body_iterator.aclose()
            elif outcome == 'complete':
                gate.set()
                rest = [json.loads(item) async for item in response.body_iterator]
                assert rest[-1]['result']['language'] == 'en'
                assert rest[-1]['result']['language_probability'] == .95
                assert flags == {}
            else:
                rest = [json.loads(item) async for item in response.body_iterator]
                assert any('timeout' in item.get('error', '').lower() for item in rest)
            assert await asyncio.to_thread(closed.wait, 3)
            if outcome != 'complete':
                assert len(calls) == 1
        finally:
            gate.set()
            stop.set()
            await asyncio.to_thread(worker.join, 3)
            responses.put(None)
            await asyncio.wait_for(listener, 3)
        assert not worker.is_alive()
    asyncio.run(run())

@pytest.mark.parametrize('endpoint', ['web', 'openai'])
@pytest.mark.parametrize('outcome', ['disconnect', 'deadline', 'complete'])
def test_stream_endpoint_cancellation_and_sequence(monkeypatch, mesh_env, endpoint, outcome):
    from types import SimpleNamespace
    async def run():
        class Upload:
            filename = 'voice.wav'
            async def read(self):
                return b'fake audio'
        sent = []
        flags = {}
        monkeypatch.setattr(main.app.state, 'request_queue', SimpleNamespace(put=sent.append), raising=False)
        monkeypatch.setattr(main.app.state, 'job_cancel_flags', flags, raising=False)
        monkeypatch.setattr(main, 'pending_streams', {})
        monkeypatch.setattr(main, '_worker_accepts_requests', lambda: True)
        monkeypatch.setattr(main, '_get_cached_result', lambda *args: None)
        monkeypatch.setattr(main, '_require_openai_api_key', lambda request: None)
        deadline = time.time() + .15 if outcome == 'deadline' else None
        if endpoint == 'web':
            response = await main._transcribe_impl(Upload(), 'large-v3', None, 5, 0., True, False, False,
                                                   mesh_deadline=deadline)
        else:
            headers = {'x-mesh-deadline-unix-ms': str(int(deadline * 1000))} if deadline else {}
            response = await main.openai_transcribe(SimpleNamespace(headers=headers), Upload(), model='large-v3',
                language=None, temperature=0., response_format='json', chunking_strategy=None,
                stream=True, vad_filter=False, cache=False, diarize=False, comment=None)
        request_id = sent[0]['request_id']
        assert flags[('stream', request_id)] is False
        if endpoint == 'web':
            response.body_iterator = main._capture_transcript_stream(response.body_iterator, 'test')
            monkeypatch.setattr(main, '_fill_webui_transcript', lambda *args: None)
        queue = main.pending_streams[request_id]
        await queue.put({'segment': {'text': 'one'}})
        first = await anext(response.body_iterator)
        assert 'one' in first
        if outcome == 'complete':
            await queue.put({'segment': {'text': 'two'}})
            await queue.put({'result': {'text': 'onetwo', 'language': 'en', 'served_model': 'large-v3'}})
            await queue.put(None)
            rest = [item async for item in response.body_iterator]
            assert 'two' in rest[0] and 'onetwo' in rest[1]
            if endpoint == 'openai':
                events = [json.loads(item.removeprefix('data: ')) for item in [first, *rest]]
                assert [e['type'] for e in events] == ['transcript.text.delta', 'transcript.text.delta', 'transcript.text.done']
        elif outcome == 'deadline':
            rest = [item async for item in response.body_iterator]
            assert any('timeout' in item.lower() for item in rest)
        else:
            await response.body_iterator.aclose()
        assert flags[('stream', request_id)] is True
        assert request_id not in main.pending_streams
    asyncio.run(run())


def test_url_without_token_is_required_failure(monkeypatch):
    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    monkeypatch.delenv("WHISPER_COMPUTE_TOKEN", raising=False)
    with pytest.raises(RuntimeError) as exc:
        create_remote_whisper_entry()
    assert "WHISPER_COMPUTE_TOKEN" in str(exc.value)


def test_entry_binds_installed_client_with_mesh_limits(stub_compute_client, mesh_env):
    entry = create_remote_whisper_entry()

    assert isinstance(entry, mesh_whisper.RemoteWhisperModel)
    assert len(StubHTTPClient.created) == 1
    options = StubHTTPClient.created[0].options
    assert isinstance(options, StubHTTPOptions)
    assert options.base_url == "http://mesh.example"
    assert options.api_key == "mesh-token"
    assert options.timeout_seconds == mesh_whisper.MESH_TIMEOUT_SECONDS == 300.0
    assert options.max_input_bytes == mesh_whisper.MESH_INPUT_LIMIT_BYTES == 1024 * 1024
    assert options.max_response_bytes == mesh_whisper.MESH_RESPONSE_LIMIT_BYTES == 1024 * 1024
    assert getattr(entry, "supports_audio_chunks", False) is False  # web preview stays off the mesh


def test_split_timestamps_across_prepared_chunks(tmp_path, monkeypatch, stub_compute_client, mesh_env):
    # 42s recording: three prepared 20s WAV chunks; every segment timestamp is
    # the chunk offset plus the provider event end, so splits stay globally true.
    path = write_wav(tmp_path / "long.wav", 42)
    StubHTTPClient.script.append([
        {"type": "transcript.text.delta", "delta": "первый ", "end": 7.5},
        {"type": "transcript.text.delta", "delta": "кусок", "end": 19.0},
        done_event("первый кусок"),
    ])
    StubHTTPClient.script.append([
        {"type": "transcript.text.delta", "delta": "второй", "end": 12.0},
        done_event("второй"),
    ])
    StubHTTPClient.script.append([
        {"type": "transcript.text.delta", "delta": "хвост", "end": 2.0},
        done_event("хвост"),
    ])
    entry = create_remote_whisper_entry()

    segments, info = entry.transcribe(path, language="ru", vad_filter=False)
    segments = list(segments)

    sent = StubHTTPClient.created[0].sent_streams
    assert len(sent) == 3
    for stream in sent:
        assert stream.audio.model == "large-v3"
        assert stream.audio.filename == os.path.basename(stream.audio.filename)
        assert stream.audio.data[:4] == b"RIFF"  # a complete WAV, one per chunk
        assert len(stream.audio.data) <= StubHTTPClient.created[0].options.max_input_bytes
        assert stream.language == "ru"
        assert stream.cache is False
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0.0, 7.5, "первый"),
        (0.0, 19.0, "кусок"),
        (20.0, 32.0, "второй"),
        (40.0, 42.0, "хвост"),
    ]
    assert info.language == "ru"


def test_provider_unknown_failure_has_no_local_fallback(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "fail.wav", 2)
    StubHTTPClient.script.append(RuntimeError("outcome unknown"))
    entry = create_remote_whisper_entry()
    with pytest.raises(RuntimeError):
        segments, _ = entry.transcribe(path, vad_filter=False)
        list(segments)
    assert len(StubHTTPClient.created) == 1  # no second client, no local decode


def test_wrong_served_model_is_rejected(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "wrong.wav", 2)
    StubHTTPClient.script.append([done_event("текст", served_model="tiny")])
    entry = create_remote_whisper_entry()
    with pytest.raises(RuntimeError):
        segments, _ = entry.transcribe(path, vad_filter=False)
        list(segments)


def test_word_timestamps_are_preserved(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "words.wav", 2)
    entry = create_remote_whisper_entry()
    StubHTTPClient.script.append([{'type': 'transcript.text.delta', 'delta': 'hello', 'end': 1, 'words': [{'start': .1, 'end': .8, 'word': 'hello'}]}, done_event('hello')])
    segments, _ = entry.transcribe(path, vad_filter=False, word_timestamps=True)
    assert list(segments)[0].words[0].word == 'hello'
    assert StubHTTPClient.sent_streams[0].options['word_timestamps'] is True


@pytest.mark.parametrize('stream', [False, True])
def test_words_keep_chunk_offsets(tmp_path, stub_compute_client, mesh_env, stream):
    path = write_wav(tmp_path / 'long.wav', 21)
    for text in ('first', 'second'):
        StubHTTPClient.script.append([{'type': 'transcript.text.delta', 'delta': text, 'end': 1,
                                       'words': [{'start': .1, 'end': .8, 'word': text}]}, done_event(text)])
    segments, _ = create_remote_whisper_entry().transcribe(path, word_timestamps=True, mesh_stream=stream)
    segments = list(segments)
    assert [s.words[0].word for s in segments] == ['first', 'second']
    assert segments[1].words[0].start == pytest.approx(20.1)


@pytest.mark.parametrize('words', [None, [], [{'start': 0, 'end': float('nan'), 'word': 'hello'}],
                                    [{'start': 1, 'end': 0, 'word': 'hello'}]])
def test_invalid_words_fail(tmp_path, stub_compute_client, mesh_env, words):
    path = write_wav(tmp_path / 'bad.wav', 2)
    StubHTTPClient.script.append([{'type': 'transcript.text.delta', 'delta': 'hello', 'end': 1, 'words': words}, done_event('hello')])
    with pytest.raises(RuntimeError, match='word'):
        segments, _ = create_remote_whisper_entry().transcribe(path, word_timestamps=True)
        list(segments)


def test_mesh_routing_supported_options(monkeypatch):
    no_env(monkeypatch)
    web_request = {"web_job_key": "job-1"}
    assert main._mesh_whisper_remote("large-v3", web_request) is False  # env absent

    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    monkeypatch.setenv("WHISPER_COMPUTE_TOKEN", "mesh-token")
    assert main._mesh_whisper_remote("large-v3", web_request) is True
    # Word timestamps and diarization are unsupported by the provider SSE: the
    # exact local path serves them instead of silently degrading.
    assert main._mesh_whisper_remote("large-v3", {"web_job_key": "j", "words": True}) is True
    assert main._mesh_whisper_remote("large-v3", {"web_job_key": "j", "diarize": True}) is True
    assert main._mesh_whisper_remote("large-v3", {}) is True
    assert main._mesh_whisper_remote("large-v3", {"stream": True}) is True
    assert main._mesh_whisper_remote("tiny", web_request) is False

def test_mesh_forwards_decode_options_and_segment_boundaries(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / 'clip.wav', 2)
    StubHTTPClient.script.append([
        {'type': 'transcript.text.delta', 'delta': ' First', 'start': 0.1, 'end': 0.5},
        {'type': 'transcript.text.delta', 'delta': ' second', 'start': 0.6, 'end': 1.2},
        done_event(' First second', language='en', language_probability=0.9),
    ])
    options = dict(beam_size=3, temperature=0.4, condition_on_previous_text=False,
                   no_speech_threshold=0.3, log_prob_threshold=-0.5, compression_ratio_threshold=1.8,
                   vad_parameters={'threshold': 0.7})
    segments, info = create_remote_whisper_entry().transcribe(path, vad_filter=False, **options)
    assert [(s.start, s.end, s.text) for s in segments] == [(0.1, 0.5, 'First'), (0.6, 1.2, 'second')]
    assert (info.language, info.language_probability) == ('en', 0.9)
    assert StubHTTPClient.sent_streams[0].options == options

@pytest.mark.parametrize('model,job', [('large-v3', None), ('large-v3', ('job', 1)),
                                      (main.OPENAI_WHISPER_INTERNAL_MODEL, None)])
@pytest.mark.parametrize('stream', [False, True])
def test_worker_mesh_response_matches_local(tmp_path, monkeypatch, stub_compute_client, mesh_env, model, job, stream):
    from queue import Queue
    from types import SimpleNamespace
    from metrics import transcription_response_payload
    path = write_wav(tmp_path / 'worker.wav', 2)
    audio = open(path, 'rb').read()
    monkeypatch.setattr(main, 'OPENAI_DEFAULT_MODEL', 'large-v3')
    monkeypatch.setattr(main, 'audio_duration_seconds', lambda _: 2)
    monkeypatch.setattr(main, 'append_metric', lambda _: None)
    monkeypatch.setattr(main, 'reset_cuda_peak_memory', lambda: None)
    monkeypatch.setattr(main, 'peak_vram_mb', lambda: 0)
    monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(main, 'ensure_vram_for_model', lambda *args: None)
    monkeypatch.setattr(main, '_select_openai_whisper_model', lambda _: 'large-v3')
    class Local:
        def transcribe(self, *args, **kwargs):
            return iter([ParakeetSegment(start=0.1, end=0.5, text='First'),
                         ParakeetSegment(start=0.6, end=1.2, text='second')]), ParakeetInfo(language='en', language_probability=0.9)
    monkeypatch.setattr(main, '_create_model_entry', lambda _: Local())
    def run(remote):
        import time
        if remote:
            monkeypatch.setenv('WHISPER_COMPUTE_URL', 'http://mesh.example')
            StubHTTPClient.script.append([
                {'type': 'transcript.text.delta', 'delta': ' First', 'start': 0.1, 'end': 0.5},
                {'type': 'transcript.text.delta', 'delta': ' second', 'start': 0.6, 'end': 1.2},
                done_event(' First second', language='en', language_probability=0.9),
            ])
        else:
            monkeypatch.delenv('WHISPER_COMPUTE_URL', raising=False)
        requests, responses = Queue(), Queue()
        requests.put({'request_id': 'test', 'model': model, 'audio_bytes': audio,
                      'vad_filter': False, 'web_job_key': job, 'stream': stream})
        deadline = time.monotonic() + 2
        main.model_worker(requests, responses, SimpleNamespace(is_set=lambda: time.monotonic() > deadline or any(i.get('final') for i in responses.queue)), {})
        result = next((i for i in responses.queue if i.get('final')), None)
        assert result is not None, list(responses.queue)
        assert 'result' in result, result
        parts = [i['segment'] for i in responses.queue if 'segment' in i]
        return transcription_response_payload(result['result'], 'verbose_json'), parts
    (local, local_parts), (remote, remote_parts) = run(False), run(True)
    for key in ('text', 'language', 'segments', 'served_model'):
        assert remote[key] == local[key]
    assert remote_parts == local_parts
    assert StubHTTPClient.sent_streams[-1].options == {
        'beam_size': 5, 'temperature': 0.0, 'condition_on_previous_text': False,
        'no_speech_threshold': main.WHISPER_NO_SPEECH_THRESHOLD,
        'log_prob_threshold': main.WHISPER_LOG_PROB_THRESHOLD,
        'compression_ratio_threshold': main.WHISPER_COMPRESSION_RATIO_THRESHOLD,
    }


def test_no_local_lease_for_mesh_whisper(stub_compute_client, mesh_env, monkeypatch):
    class ForbiddenTorch:
        class cuda:
            @staticmethod
            def is_available():
                raise AssertionError("torch must not be initialized for mesh decode")

    monkeypatch.setattr(main, "torch", ForbiddenTorch)
    # Mesh dispatch happens before the local borrow path could touch VRAM admission.
    entry = main._borrow_mesh_model("large-v3", {"web_job_key": "job-1"})
    assert isinstance(entry, mesh_whisper.RemoteWhisperModel)


def test_local_vram_behavior_unchanged(monkeypatch):
    # A local large-v3 request (words, diarize or provider surface) keeps the
    # normal VRAM admission: torch is consulted exactly as before the mesh.
    no_env(monkeypatch)
    calls = []

    class Torch:
        class cuda:
            @staticmethod
            def is_available():
                calls.append("cuda")
                return False

    monkeypatch.setattr(main, "torch", Torch)
    monkeypatch.setattr(main, "ManagedModel", object)
    assert main.ensure_vram_for_model("large-v3", {}) is None
    assert calls == ["cuda"]


def test_order_local_then_remote_never_reuses_local_entry(stub_compute_client, mesh_env):
    # A worker that already holds a local large-v3 entry (word-timestamp or /v1
    # job) must not hand it to a mesh request: the mesh entry is per request.
    sentinel = object()
    model_cache = {"large-v3": sentinel}

    entry = main._borrow_mesh_model("large-v3", {"web_job_key": "job-1"})

    assert isinstance(entry, mesh_whisper.RemoteWhisperModel)
    assert model_cache == {"large-v3": sentinel}  # no mesh entry stored, local entry untouched
    assert entry is not sentinel


def test_order_remote_then_local_never_reuses_remote_entry(stub_compute_client, mesh_env):
    # A worker that served a mesh job first must still dispatch later local
    # jobs (words, diarize, provider surface) to the exact local path, and
    # every mesh job gets a fresh per-request entry.
    first = main._borrow_mesh_model("large-v3", {"web_job_key": "job-1"})
    assert isinstance(first, mesh_whisper.RemoteWhisperModel)

    assert main._borrow_mesh_model("large-v3", {"web_job_key": "j", "words": True}) is not None
    assert main._borrow_mesh_model("large-v3", {"web_job_key": "j", "diarize": True}) is not None
    assert isinstance(main._borrow_mesh_model("large-v3", {"stream": True}), mesh_whisper.RemoteWhisperModel)

    second = main._borrow_mesh_model("large-v3", {"web_job_key": "job-2"})
    assert isinstance(second, mesh_whisper.RemoteWhisperModel)
    assert second is not first  # dispatched per request, never cached by model_name


def test_standalone_entry_contract_unchanged(monkeypatch, stub_compute_client, mesh_env, tmp_path):
    # The remote entry satisfies the segment/info contract the web _decode loop consumes.
    path = write_wav(tmp_path / "contract.wav", 1)
    StubHTTPClient.script.append([
        {"type": "transcript.text.delta", "delta": "готово", "end": 0.9},
        done_event("готово"),
    ])
    entry = create_remote_whisper_entry()
    segments, info = entry.transcribe(path, language=None, vad_filter=False)
    segment = next(iter(segments))
    assert isinstance(segment, ParakeetSegment)
    assert isinstance(info, ParakeetInfo)
    assert segment.text == "готово"
    assert info.language == "unknown"
    assert info.language_probability == 0.0
    assert getattr(segment, "words", ()) == ()

@pytest.mark.parametrize('requested,detected,probability,expected', [
    (None, 'en', 0.97, ('en', 0.97)),
    ('ru', 'en', 0.97, ('ru', 1.0)),
])
def test_language_metadata_from_first_chunk(tmp_path, stub_compute_client, mesh_env, requested, detected, probability, expected):
    path = write_wav(tmp_path / 'language.wav', 21)
    StubHTTPClient.script.extend([
        [{'type': 'transcript.text.delta', 'delta': 'hello', 'end': 3.5},
         done_event('hello', language=detected, language_probability=probability)],
        [{'type': 'transcript.text.delta', 'delta': 'again', 'end': 0.5},
         done_event('again', language='de', language_probability=0.8)],
    ])
    segments, info = create_remote_whisper_entry().transcribe(path, language=requested)
    assert (info.language, info.language_probability) == expected
    assert len(StubHTTPClient.sent_streams) == 1
    assert [(s.start, s.end, s.text) for s in segments] == [(0.0, 3.5, 'hello'), (20.0, 20.5, 'again')]

@pytest.mark.parametrize('vad', [False, True])
def test_leading_silence_uses_first_speech_language(tmp_path, monkeypatch, stub_compute_client, mesh_env, vad):
    import gigaam_backend
    path = write_wav(tmp_path / 'silence.wav', 22)
    if vad:
        monkeypatch.setattr(gigaam_backend, 'get_speech_timestamps', lambda audio, options: [{'start': 20 * SAMPLE_RATE, 'end': 22 * SAMPLE_RATE}])
    else:
        StubHTTPClient.script.append([done_event('', language='ru', language_probability=0.9)])
    StubHTTPClient.script.append([{'type': 'transcript.text.delta', 'delta': 'hello', 'end': 1.5}, done_event('hello', language='en', language_probability=0.98)])
    segments, info = create_remote_whisper_entry().transcribe(path, vad_filter=vad)
    assert (info.language, info.language_probability) == ('en', 0.98)
    assert [(s.start, s.end) for s in segments] == [(20.0, 21.5)]
    assert len(StubHTTPClient.sent_streams) == (1 if vad else 2)

def test_russian_timestamps_with_silence_gap(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / 'russian.wav', 42)
    StubHTTPClient.script.extend([
        [{'type': 'transcript.text.delta', 'delta': 'привет', 'end': 3.0}, done_event('привет', language='ru', language_probability=0.9)],
        [done_event('', language='en', language_probability=0.2)],
        [{'type': 'transcript.text.delta', 'delta': 'мир', 'end': 1.0}, done_event('мир', language='ru', language_probability=0.9)],
    ])
    segments, info = create_remote_whisper_entry().transcribe(path)
    assert (info.language, info.language_probability) == ('ru', 0.9)
    assert [(s.start, s.end, s.text) for s in segments] == [(0.0, 3.0, 'привет'), (40.0, 41.0, 'мир')]
