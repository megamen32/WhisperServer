import os
import asyncio
import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gigaam_provider as provider


def test_whisper_words_are_optional(monkeypatch):
    class Entry:
        def acquire(self): pass
        def inference(self):
            from contextlib import nullcontext
            segment = SimpleNamespace(text='hi', start=0, end=1,
                                      words=[SimpleNamespace(start=0, end=1, word='hi')])
            return nullcontext(SimpleNamespace(transcribe=lambda *a, **k: ([segment], SimpleNamespace(language='en', language_probability=1))))
        def touch(self, **kwargs): pass
    monkeypatch.setattr(provider.state, 'whisper', Entry())
    event = provider._whisper_events(b'', None, {'word_timestamps': True})[0]
    assert event['words'] == [{'start': 0, 'end': 1, 'word': 'hi'}]
    assert 'words' not in provider._whisper_events(b'', None, {'word_timestamps': False})[0]


def test_diarization_rejects_bad_identifier(monkeypatch, tmp_path):
    monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(tmp_path))
    response = TestClient(provider.app).post('/v1/audio/transcriptions', data={'model': 'whisper-community-1', 'stream': 'true'}, files={'file': ('id', b'../bad')})
    assert response.status_code == 400


def test_diarization_cpu_runs_once_and_unloads(monkeypatch, tmp_path):
    import diarization_backend
    calls = []
    class Model:
        def diarize(self, samples, hook):
            calls.append(samples.tolist())
            hook('embedding', total=1, completed=1)
            return [{'start': 0, 'end': 1, 'speaker': 'SPEAKER_00'}]
        def unload(self):
            calls.append('unloaded')
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cpu')
    path = tmp_path / 'audio.pcm'
    path.write_bytes(b'\x00' * 8)
    events = []
    provider._diarization_events(os.open(path, os.O_RDONLY), threading.Event(), None, events.append)
    assert calls == [[0.0, 0.0], 'unloaded']
    assert events[-1]['device'] == 'cpu'
    assert events[-1]['turns'][0]['speaker'] == 'SPEAKER_00'


def test_diarization_cancel_before_model(monkeypatch, tmp_path):
    import diarization_backend
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: pytest.fail('must not load'))
    path = tmp_path / 'audio.pcm'
    path.write_bytes(b'\x00' * 4)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(provider.RequestCancelled):
        provider._diarization_events(os.open(path, os.O_RDONLY), cancelled, None, lambda event: None)


def test_diarization_hook_cancels_and_unloads(monkeypatch, tmp_path):
    import diarization_backend
    cancelled = threading.Event()
    unloaded = []
    class Model:
        def diarize(self, samples, hook):
            cancelled.set()
            hook('embedding')
        def unload(self):
            unloaded.append(True)
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cpu')
    path = tmp_path / 'audio.pcm'
    path.write_bytes(b'\x00' * 4)
    with pytest.raises(provider.RequestCancelled):
        provider._diarization_events(os.open(path, os.O_RDONLY), cancelled, None, lambda event: None)
    assert unloaded == [True]


def test_endpoint_stream_and_invalid_spool_files(monkeypatch, tmp_path):
    import diarization_backend
    class Model:
        def diarize(self, samples, hook):
            hook('waiting', total=None, completed=None)
            hook('embedding', total=2, completed=1)
            return [{'start': 0.0, 'end': 1.0, 'speaker': 'SPEAKER_00'}]
        def unload(self): pass
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cpu')
    monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(tmp_path))
    monkeypatch.setattr(provider, 'CancellableAcquisition', lambda *args, **kwargs: SimpleNamespace())
    ident = 'a' * 32
    (tmp_path / (ident + '.pcm')).write_bytes(b'\x00' * 4)
    client = TestClient(provider.app)
    def post(value):
        return client.post('/v1/audio/transcriptions', data={'model': 'whisper-community-1', 'stream': 'true'}, files={'file': ('id', value)})
    response = post(ident.encode())
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    assert events == [{'type': 'diarization.progress', 'step': 'embedding', 'total': 2, 'completed': 1},
                      {'type': 'transcript.text.done', 'served_model': 'whisper-community-1', 'turns': [{'start': 0.0, 'end': 1.0, 'speaker': 'SPEAKER_00'}], 'device': 'cpu'}]
    assert post(b'A' * 32).status_code == 400
    assert post(b'b' * 32).status_code == 400
    (tmp_path / ('b' * 32 + '.pcm')).symlink_to(tmp_path / (ident + '.pcm'))
    assert post(b'b' * 32).status_code == 400
    (tmp_path / ('c' * 32 + '.pcm')).write_bytes(b'123')
    assert post(b'c' * 32).status_code == 400


def test_response_closes_source_when_never_iterated(monkeypatch, tmp_path):
    source = (tmp_path / 'file').open('w+b')
    response = provider._ClosingStreamingResponse(provider._stream_whisper(source, None, None, None, None), resource=source)
    async def fail(*args):
        raise asyncio.CancelledError()
    monkeypatch.setattr(provider.StreamingResponse, '__call__', fail)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(response({}, None, None))
    assert source.closed


@pytest.mark.parametrize('cancel,unload_fails', [(True, False), (False, True)])
def test_managed_release_after_inference_even_on_failure(monkeypatch, tmp_path, cancel, unload_fails):
    import diarization_backend
    events = []
    cancelled = threading.Event()
    class Model:
        device = 'cpu'
        def to_device(self, device):
            events.append('promote')
            self.device = device
            return self
        def diarize(self, samples, hook):
            events.append('infer')
            if cancel:
                cancelled.set()
                hook('embedding')
            return []
        def unload(self):
            events.append('unload')
            if unload_fails:
                raise RuntimeError('unload failed')
    class Entry:
        lease = None
        def __init__(self, **kwargs):
            assert kwargs['model_id'] == 'mesh-whisper-community-1'
            assert kwargs['vram_mb'] == 1536
            self.loader = kwargs['loader']
        def acquire(self, cancellation=None, acquisition=None):
            events.append('admit')
            self.model = self.loader()
        @contextmanager
        def inference(self):
            events.append('enter')
            try: yield self.model
            finally: events.append('exit')
        def release(self): events.append('release')
    monkeypatch.setattr(provider, 'ManagedModel', Entry)
    monkeypatch.setattr(provider, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cuda')
    path = tmp_path / 'audio.pcm'
    path.write_bytes(b'\x00' * 4)
    with pytest.raises(provider.RequestCancelled if cancel else RuntimeError):
        provider._diarization_events(os.open(path, os.O_RDONLY), cancelled, SimpleNamespace(), lambda event: None)
    assert events.index('admit') < events.index('promote') < events.index('infer')
    assert events.index('infer') < events.index('exit') < events.index('release')
    assert events.count('release') == 1


def test_managed_queued_cancellation_never_infers(monkeypatch, tmp_path):
    import concurrent.futures
    import diarization_backend
    entered, cancelled = threading.Event(), threading.Event()
    calls = []
    class Model:
        def unload(self): calls.append('unload')
        def diarize(self, *args, **kwargs): pytest.fail('must not infer')
    class Entry:
        lease = None
        def __init__(self, **kwargs): pass
        def acquire(self, cancellation=None, acquisition=None):
            entered.set()
            assert cancellation.wait(2)
            raise RuntimeError('acquisition cancelled')
        def inference(self): pytest.fail('must not enter inference')
        def release(self): calls.append('release')
    monkeypatch.setattr(provider, 'ManagedModel', Entry)
    monkeypatch.setattr(provider, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cuda')
    path = tmp_path / 'audio.pcm'
    path.write_bytes(b'\x00' * 4)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(provider._diarization_events, os.open(path, os.O_RDONLY), cancelled, SimpleNamespace(), lambda event: None)
        assert entered.wait(2)
        cancelled.set()
        with pytest.raises(provider.RequestCancelled):
            future.result(timeout=2)
    assert calls == ['unload', 'release']
