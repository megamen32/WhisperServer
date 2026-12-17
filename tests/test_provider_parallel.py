import asyncio
import json
import logging
import subprocess
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace

from fastapi.testclient import TestClient

import gigaam_provider as provider


def test_inference_logged_with_uvicorn_default_handlers():
    code = '''
import logging.config
from uvicorn.config import LOGGING_CONFIG
logging.config.dictConfig(LOGGING_CONFIG)
import gigaam_provider as provider
with provider._inference_log(provider.COMMUNITY, 'cpu'):
    pass
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert '"start_ns"' in result.stderr
    assert '"model": "whisper-community-1"' in result.stderr


def test_inference_logged_with_default_warning_root(monkeypatch, caplog):
    root = logging.getLogger()
    monkeypatch.setattr(root, 'level', logging.WARNING)
    monkeypatch.setattr(provider.logger, 'level', logging.NOTSET)
    with provider._inference_log(provider.COMMUNITY, 'cpu'):
        pass
    record = json.loads(caplog.records[-1].message)
    assert record['event'] == 'inference'
    assert record['model'] == provider.COMMUNITY
    assert set(record) == {'event', 'model', 'device', 'gpu_uuid', 'start_ns', 'end_ns'}


def test_stt_only_lifespan_and_rejection(monkeypatch):
    monkeypatch.setenv('WHISPER_STT_ONLY', '1')
    monkeypatch.setattr(provider, '_create_entry', lambda: (_ for _ in ()).throw(AssertionError('eager load')))
    async def check():
        async with provider.lifespan(provider.app):
            assert provider.state.ready
            assert provider.state.entry is None
    asyncio.run(check())
    response = TestClient(provider.app).post('/v1/audio/transcriptions', data={'model': 'gigaam-v3'}, files={'file': ('x', b'x')})
    assert response.status_code == 503


def test_inline_community_without_spool(monkeypatch):
    import diarization_backend
    monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cpu')
    monkeypatch.delenv('WHISPER_DIARIZATION_SPOOL', raising=False)
    monkeypatch.setattr(provider, 'CancellableAcquisition', lambda *args, **kwargs: SimpleNamespace())
    class Model:
        def diarize(self, samples, hook):
            assert samples.tolist() == [0.0]
            return []
        def unload(self): pass
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    client = TestClient(provider.app)
    def post(data, name='samples.f32'):
        return client.post('/v1/audio/transcriptions', data={'model': provider.COMMUNITY, 'stream': 'true'}, files={'file': (name, data)})
    assert post(b'\0' * 4).status_code == 200
    assert post(b'\0' * 3).status_code == 400
    assert post(b'\0' * (16 * 1024 * 1024 + 1)).status_code == 413
    assert post(b'\0' * 4, 'other').status_code == 503


def test_parallel_lock_and_cpu_inference_log(monkeypatch, caplog):
    import diarization_backend
    import tempfile
    monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cpu')
    class Model:
        def diarize(self, samples, hook):
            assert provider._request_lock.locked()
            assert provider._community_lock.locked()
            return []
        def unload(self): pass
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    with tempfile.TemporaryFile() as f, provider._request_lock, caplog.at_level(logging.INFO, logger='gigaam_provider'):
        f.write(b'\0' * 4)
        f.flush()
        provider._diarization_events(f, threading.Event(), None, lambda event: None)
    record = json.loads(caplog.records[-1].message)
    assert record['model'] == provider.COMMUNITY and record['device'] == 'cpu'
    assert record['gpu_uuid'] is None and record['start_ns'] <= record['end_ns']


def test_whisper_log_includes_lazy_iteration_and_gpu_uuid(monkeypatch, caplog):
    steps = []
    monkeypatch.setattr(provider, 'torch', SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda index: SimpleNamespace(uuid='GPU-test'))))
    class Model:
        def transcribe(self, *args, **kwargs):
            def segments():
                steps.append('iteration')
                yield SimpleNamespace(text='private', start=0, end=1)
            return segments(), SimpleNamespace(language='en', language_probability=1)
    class Entry:
        def acquire(self): pass
        def inference(self): return nullcontext(Model())
        def touch(self, **kwargs): pass
    monkeypatch.setattr(provider.state, 'whisper', Entry())
    with caplog.at_level(logging.INFO, logger='gigaam_provider'):
        provider._whisper_events(b'private audio', None, {})
    record = json.loads(next(r.message for r in caplog.records if r.message.startswith('{')))
    assert steps == ['iteration'] and record['gpu_uuid'] == 'GPU-test'
    assert record['start_ns'] <= record['end_ns']
    assert 'private' not in caplog.text


def test_community_gpu_admission_precedes_promotion(monkeypatch, caplog):
    import diarization_backend
    import tempfile
    steps = []
    monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
    monkeypatch.setenv('WHISPER_DIARIZATION_DEVICE', 'cuda')
    monkeypatch.setenv('WHISPER_GPU_UUID', 'fallback-uuid')
    monkeypatch.setattr(provider, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    class Model:
        device = 'cuda'
        def to_device(self, device):
            assert steps == ['admitted']
            steps.append('promoted')
            return self
        def diarize(self, samples, hook):
            steps.append('inference')
            return []
        def unload(self): steps.append('unloaded')
    class Entry:
        lease = None
        def __init__(self, *, loader, **kwargs): self.loader = loader
        def acquire(self, *, cancellation, acquisition):
            steps.append('admitted')
            self.model = self.loader()
        def inference(self): return nullcontext(self.model)
        def release(self): steps.append('released')
    monkeypatch.setattr(provider, 'ManagedModel', Entry)
    monkeypatch.setattr(diarization_backend.Community1Model, 'from_pretrained', lambda device: Model())
    with tempfile.TemporaryFile() as f, caplog.at_level(logging.INFO, logger='gigaam_provider'):
        f.write(b'\0' * 4)
        f.flush()
        provider._diarization_events(f, threading.Event(), None, lambda event: None)
    assert steps == ['admitted', 'promoted', 'inference', 'unloaded', 'released']
    record = json.loads(caplog.records[-1].message)
    assert record['device'] == 'cuda' and record['gpu_uuid'] == 'fallback-uuid'
