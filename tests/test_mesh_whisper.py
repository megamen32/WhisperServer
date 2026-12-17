"""Remote Whisper large-v3 consumer: prepared chunks over the mesh provider SSE."""

import os
import sys
import types
import wave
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
    assert options.timeout_seconds == mesh_whisper.MESH_TIMEOUT_SECONDS == 115.0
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


def test_unsupported_word_timestamps_are_a_tripwire(tmp_path, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "words.wav", 2)
    entry = create_remote_whisper_entry()
    with pytest.raises(RuntimeError) as exc:
        entry.transcribe(path, vad_filter=False, word_timestamps=True)
    assert "word" in str(exc.value).lower()
    assert StubHTTPClient.sent_streams == []  # nothing was sent to the provider


def test_mesh_routing_supported_options(monkeypatch):
    no_env(monkeypatch)
    web_request = {"web_job_key": "job-1"}
    assert main._mesh_whisper_remote("large-v3", web_request) is False  # env absent

    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    monkeypatch.setenv("WHISPER_COMPUTE_TOKEN", "mesh-token")
    assert main._mesh_whisper_remote("large-v3", web_request) is True
    # Word timestamps and diarization are unsupported by the provider SSE: the
    # exact local path serves them instead of silently degrading.
    assert main._mesh_whisper_remote("large-v3", {"web_job_key": "j", "words": True}) is False
    assert main._mesh_whisper_remote("large-v3", {"web_job_key": "j", "diarize": True}) is False
    assert main._mesh_whisper_remote("large-v3", {}) is True
    assert main._mesh_whisper_remote("large-v3", {"stream": True}) is False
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
def test_worker_mesh_response_matches_local(tmp_path, monkeypatch, stub_compute_client, mesh_env, model, job):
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
                      'vad_filter': False, 'web_job_key': job})
        deadline = time.monotonic() + 2
        main.model_worker(requests, responses, SimpleNamespace(is_set=lambda: time.monotonic() > deadline or any(i.get('final') for i in responses.queue)), {})
        result = next((i for i in responses.queue if i.get('final')), None)
        assert result is not None, list(responses.queue)
        assert 'result' in result, result
        return transcription_response_payload(result['result'], 'verbose_json')
    local, remote = run(False), run(True)
    for key in ('text', 'language', 'segments', 'served_model'):
        assert remote[key] == local[key]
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

    assert main._borrow_mesh_model("large-v3", {"web_job_key": "j", "words": True}) is None
    assert main._borrow_mesh_model("large-v3", {"web_job_key": "j", "diarize": True}) is None
    assert main._borrow_mesh_model("large-v3", {"stream": True}) is None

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
