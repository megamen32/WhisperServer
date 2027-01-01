"""Worker-level checks for concurrent mesh transcription and diarization."""
import queue
import threading
import time
from types import SimpleNamespace

import pytest

import main
import mesh_diarization
from mesh_whisper import provider_wait


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('model', ['large-v3', main.OPENAI_WHISPER_INTERNAL_MODEL])
def test_mesh_worker_runs_both_passes_together(tmp_path, monkeypatch, stream, model):
    monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
    monkeypatch.setenv('WHISPER_COMPUTE_URL', 'http://mesh.invalid')
    monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(tmp_path))
    monkeypatch.setenv('WHISPER_CHECKPOINT_DB', str(tmp_path / 'checkpoints.sqlite'))
    monkeypatch.setenv('WHISPER_PCM_DIR', str(tmp_path / 'pcm'))
    monkeypatch.setattr(main, 'OPENAI_DEFAULT_MODEL', 'large-v3')
    monkeypatch.setattr(main, '_mesh_whisper_remote', lambda name, request: name == 'large-v3')
    monkeypatch.setattr(main, 'audio_duration_seconds', lambda _: 2)
    monkeypatch.setattr(main, 'append_metric', lambda _: None)
    monkeypatch.setattr(main, 'reset_cuda_peak_memory', lambda: None)
    monkeypatch.setattr(main, 'peak_vram_mb', lambda: 0)
    monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    barrier = threading.Barrier(2, timeout=2)
    groups = {}

    class RemoteDiarizer:
        device = 'remote'
        def __init__(self, cancel_check):
            self.cancel_check = cancel_check

    class RemoteASR:
        def transcribe(self, *args, **kwargs):
            groups['asr'] = getattr(self, 'placement_group', None)
            assert callable(kwargs.get('cancel_check'))
            barrier.wait()
            segment = SimpleNamespace(start=0., end=1., text='hello', words=[])
            return iter([segment]), SimpleNamespace(language='en', language_probability=1.)

    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider() as remote:
            groups['diarize'] = getattr(remote, 'placement_group', None)
            barrier.wait()
        return [{'start': 0., 'end': 2., 'speaker': 'SPEAKER_00'}]

    monkeypatch.setattr(mesh_diarization, 'RemoteDiarizer', RemoteDiarizer)
    monkeypatch.setattr(main, '_borrow_mesh_model', lambda name, request: RemoteASR())
    monkeypatch.setattr(main, 'diarize_audio', diarize)
    requests, responses = queue.Queue(), queue.Queue()
    requests.put({'request_id': 'parallel', 'model': model, 'audio_bytes': b'audio',
                  'diarize': True, 'stream': stream, 'vad_filter': False})
    deadline = None
    def is_stopped():
        nonlocal deadline
        if deadline is None:
            deadline = time.monotonic() + 5
        return time.monotonic() > deadline or any(
            item.get('final') or item.get('error') for item in responses.queue)
    stop = SimpleNamespace(is_set=is_stopped)
    main.model_worker(requests, responses, stop, {})
    terminal = next(item for item in responses.queue if item.get('final') or item.get('error'))
    assert 'result' in terminal, terminal
    assert len(groups['asr']) == 32 and groups['asr'] == groups['diarize']
    assert terminal['result']['segments'][0]['speaker'] == 'SPEAKER_00'
    if stream:
        assert [item['segment']['text'] for item in responses.queue if 'segment' in item] == ['hello']


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
    monkeypatch.setenv('WHISPER_COMPUTE_URL', 'http://mesh.invalid')
    monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(tmp_path))
    monkeypatch.setenv('WHISPER_CHECKPOINT_DB', str(tmp_path / 'checkpoints.sqlite'))
    monkeypatch.setenv('WHISPER_PCM_DIR', str(tmp_path / 'pcm'))
    monkeypatch.setattr(main, '_mesh_whisper_remote', lambda name, request: name == 'large-v3')
    monkeypatch.setattr(main, 'audio_duration_seconds', lambda _: 2)
    monkeypatch.setattr(main, 'append_metric', lambda _: None)
    monkeypatch.setattr(main, 'reset_cuda_peak_memory', lambda: None)
    monkeypatch.setattr(main, 'peak_vram_mb', lambda: 0)
    monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(main, '_prune_idle_diarizer', lambda: None)
    monkeypatch.setattr(main, '_clear_idle_diarizer', lambda: None)
    requests, responses = queue.Queue(), queue.Queue()
    flags = {}
    class RemoteDiarizer:
        device = 'remote'
        def __init__(self, cancel_check):
            self.cancel_check = cancel_check
    monkeypatch.setattr(mesh_diarization, 'RemoteDiarizer', RemoteDiarizer)

    def run(asr, diarize, *, execution_state=None, **request):
        monkeypatch.setattr(main, '_borrow_mesh_model', lambda name, request: asr)
        monkeypatch.setattr(main, 'diarize_audio', diarize)
        requests.put({'request_id': 'job', 'model': 'large-v3', 'audio_bytes': b'audio',
                      'diarize': True, 'stream': True, 'vad_filter': False, **request})
        deadline = None
        def is_stopped():
            nonlocal deadline
            if deadline is None:
                deadline = time.monotonic() + 4
            return time.monotonic() > deadline or any(
                'final' in item or 'error' in item for item in responses.queue)
        stop = SimpleNamespace(is_set=is_stopped)
        main.model_worker(requests, responses, stop, {}, flags, execution_state)
        return list(responses.queue)
    return SimpleNamespace(run=run, responses=responses, flags=flags, monkeypatch=monkeypatch)


def test_pending_parallel_diarization_stays_visible_through_cancellation_cleanup(worker):
    import sys

    worker.monkeypatch.setitem(
        sys.modules, 'gigaam_backend',
        SimpleNamespace(cleanup_stale_chunk_plans=lambda *args: None))
    entered, release = threading.Event(), threading.Event()

    class ASR:
        def transcribe(self, *args, **kwargs):
            return iter([]), SimpleNamespace(language='en', language_probability=1.)

    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider():
            entered.set()
            assert release.wait(3)
        return [{'start': 0., 'end': 2., 'speaker': 'SPEAKER_00'}]

    state = {'snapshot': {'generation': 0, 'phase': 'idle'}}
    results = []
    thread = threading.Thread(
        target=lambda: results.append(worker.run(
            ASR(), diarize, execution_state=state, web_job_key=('owner', 1))),
        daemon=True)
    thread.start()
    assert entered.wait(2)
    deadline = time.monotonic() + 2
    while (state['snapshot'].get('phase') != 'idle'
           or not state.get('background')):
        assert time.monotonic() < deadline, state
        time.sleep(.005)
    pending = state['background']['job']
    assert pending['request_id'] == 'job'
    assert pending['job_key'] == ['owner', 1]
    assert pending['phase'] == 'diarization'
    assert pending['unit'] == 'global-diarization'

    worker.flags[('owner', 1)] = True
    time.sleep(.1)
    assert thread.is_alive()
    assert state['background']['job']['request_id'] == 'job'
    release.set()
    thread.join(4)
    assert not thread.is_alive()
    assert any(item.get('final') and item.get('error_code') == 'web_job_cancelled'
               for item in results[0])
    assert state['background'] == {}


def test_stream_flushes_buffer_when_turns_arrive_without_another_segment(worker):
    emitted = threading.Event()
    first = threading.Event()
    class ASR:
        def transcribe_steps(self, *args, **kwargs):
            def segments():
                first.set()
                yield SimpleNamespace(start=0., end=1., text='one', words=[])
                deadline = time.monotonic() + 2
                while not any('segment' in item for item in worker.responses.queue):
                    kwargs['cancel_check']()
                    if time.monotonic() > deadline:
                        raise RuntimeError('buffer was not flushed')
                    yield provider_wait(lambda: False, in_flight=True)
                emitted.set()
                yield SimpleNamespace(start=1., end=2., text='two', words=[])
            return segments(), SimpleNamespace(language='en', language_probability=1.)
    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider():
            assert first.wait(2)
            return [{'start': 0., 'end': 2., 'speaker': 'SPEAKER_00'}]
    result = worker.run(ASR(), diarize)
    assert emitted.is_set(), result
    assert [item['segment']['text'] for item in result if 'segment' in item] == ['one', 'two']
    assert next(item for item in result if item.get('final'))['result']['text'] == 'one two'


def test_parallel_word_offsets_and_speakers_are_preserved(worker):
    barrier = threading.Barrier(2, timeout=2)
    class ASR:
        def transcribe(self, *args, **kwargs):
            barrier.wait()
            words = [SimpleNamespace(start=10.1, end=10.4, word='one'),
                     SimpleNamespace(start=11.2, end=11.5, word=' two')]
            segment = SimpleNamespace(start=10., end=12., text='one two', words=words)
            return iter([segment]), SimpleNamespace(language='en', language_probability=1.)
    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider():
            barrier.wait()
            return [{'start': 10., 'end': 11., 'speaker': 'SPEAKER_00'},
                    {'start': 11., 'end': 12., 'speaker': 'SPEAKER_01'}]
    result = worker.run(ASR(), diarize, words=True)
    parts = [item for item in result if 'segment' in item]
    assert [(p['segment']['speaker'], p['segment']['start'], p['words'][0]['start'])
            for p in parts] == [('SPEAKER_00', 10.1, 10.1), ('SPEAKER_01', 11.2, 11.2)]


@pytest.mark.parametrize('failed', ['asr', 'diarize', 'cancel'])
def test_failure_cancels_and_joins_sibling_before_audio_cleanup(worker, failed):
    started = threading.Barrier(2, timeout=2)
    joined = threading.Event()
    paths = []
    class ASR:
        def transcribe(self, path, **kwargs):
            paths.append(path)
            def segments():
                started.wait()
                if failed == 'asr':
                    raise RuntimeError('asr failed')
                try:
                    while True:
                        kwargs['cancel_check']()
                        time.sleep(.01)
                finally:
                    assert __import__('os').path.exists(path)
                    joined.set()
                yield
            return segments(), SimpleNamespace(language='en', language_probability=1.)
    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider() as remote:
            started.wait()
            if failed == 'diarize':
                raise RuntimeError('diarize failed')
            if failed == 'cancel':
                worker.flags[('stream', 'job')] = True
            try:
                while True:
                    remote.cancel_check()
                    time.sleep(.01)
            finally:
                assert __import__('os').path.exists(path)
                joined.set()
    result = worker.run(ASR(), diarize)
    assert joined.is_set(), result
    assert any('error' in item for item in result), result
    assert not __import__('os').path.exists(paths[0])


@pytest.mark.parametrize('mode', ['disabled', 'no_spool', 'other_model', 'saved'])
def test_legacy_requests_remain_sequential_without_a_group(worker, mode):
    calls = []
    if mode == 'disabled':
        worker.monkeypatch.setenv('WHISPER_MESH_PARALLEL', '0')
    elif mode == 'no_spool':
        worker.monkeypatch.delenv('WHISPER_DIARIZATION_SPOOL')
        worker.monkeypatch.setattr(main, '_diarization_model_session',
                                   lambda **kwargs: __import__('contextlib').nullcontext(SimpleNamespace(device='cpu')))
    elif mode == 'saved':
        class Checkpoints:
            def __init__(self, path):
                pass
            def get(self, signature, unit):
                return {'turns': [{'start': 0., 'end': 2., 'speaker': 'SPEAKER_00'}]}
            def put(self, signature, unit, payload):
                return payload
        worker.monkeypatch.setattr(main, 'AudioCheckpoints', Checkpoints)
        import diarization_backend
        worker.monkeypatch.setattr(diarization_backend, 'DIARIZATION_MODEL_REVISION', 'test', raising=False)
    class ASR:
        def transcribe(self, *args, **kwargs):
            calls.append(('asr', getattr(self, 'placement_group', None)))
            return iter([SimpleNamespace(start=0., end=1., text='hello', words=[])]), SimpleNamespace(language='en', language_probability=1.)
    def diarize(path, vad_filter, model_provider, **kwargs):
        with model_provider() as remote:
            calls.append(('diarize', getattr(remote, 'placement_group', None)))
        return [{'start': 0., 'end': 2., 'speaker': 'SPEAKER_00'}]
    result = worker.run(ASR(), diarize, model='parakeet-v3' if mode == 'other_model' else 'large-v3')
    assert any(item.get('final') and 'result' in item for item in result), result
    assert calls == ([('asr', None)] if mode == 'saved' else [('diarize', None), ('asr', None)])
