"""Unit tests for the loopback gigaam_provider FastAPI app (no GPU runtime)."""
import concurrent.futures
import io
import time
import wave
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gigaam_provider as provider


def make_wav(seconds=0.5, *, channels=1, rate=16000, width=2):
    frames = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames * channels)
    return buffer.getvalue()


class FakeModel:
    active = 0
    max_active = 0

    def __init__(self, device):
        self.device = device
        self._model = SimpleNamespace(transcribe=self._transcribe)

    @classmethod
    def from_pretrained(cls, device):
        return cls(device)

    def to_device(self, device):
        self.device = device
        return self

    def unload(self):
        self.device = "unloaded"

    def _transcribe(self, path):
        type(self).active += 1
        type(self).max_active = max(type(self).max_active, type(self).active)
        with open(path, "rb") as handle:
            handle.read()
        time.sleep(0.05)
        type(self).active -= 1
        return "  привіт світ  "


class FakeBroker:
    instances = []
    events = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.loader = kwargs["loader"]
        self.model = None
        self.current_device = "unloaded"
        type(self).instances.append(self)

    def acquire(self, **kwargs):
        if self.model is not None and self.current_device == "cuda":
            return self.model
        type(self).events.append("acquire")
        self.model = self.loader()
        self.current_device = "cuda"
        return self.model

    @contextmanager
    def inference(self):
        assert self.model is not None, "inference() without an acquired model"
        yield self.model

    def touch(self, active=True):
        type(self).events.append(("touch", active))

    def release(self):
        type(self).events.append("release")
        self.model = None
        self.current_device = "unloaded"


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(provider, "ManagedModel", FakeBroker)
    monkeypatch.setattr(provider, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(provider, "GigaAMModel", FakeModel)
    FakeBroker.instances = []
    FakeBroker.events = []
    FakeModel.active = FakeModel.max_active = 0
    return SimpleNamespace(broker=FakeBroker, model=FakeModel)


def post(client, *, model="gigaam-v3", data=None, response_format=None):
    files = {"file": ("audio.wav", data if data is not None else make_wav(), "audio/wav")}
    payload = {"model": model}
    if response_format is not None:
        payload["response_format"] = response_format
    return client.post("/v1/audio/transcriptions", data=payload, files=files)


def test_health_reports_ready_after_startup(runtime):
    with TestClient(provider.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "gigaam-v3", "ready": True, "unresolved_leases": 0}


def test_transcription_returns_stripped_text_and_serializes(runtime):
    with TestClient(provider.app) as client:
        response = post(client)
    assert response.status_code == 200
    assert response.json() == {"text": "привіт світ"}
    assert runtime.model.max_active == 1
    assert runtime.broker.events.count(("touch", True)) == 1


def test_expired_mesh_deadline_prevents_inference(runtime, monkeypatch):
    calls = []
    class Acquisition:
        def __init__(self, *args, **kwargs): pass
        def cancel(self):
            calls.append('cancel')
            return SimpleNamespace(status='cancelled')
    monkeypatch.setattr(provider, 'CancellableAcquisition', Acquisition)
    with TestClient(provider.app) as client:
        response = client.post('/v1/audio/transcriptions', headers={'X-Mesh-Deadline-Unix-Ms': '1'},
                               files={'file': ('clip.wav', make_wav())}, data={'model': 'gigaam-v3'})
    assert response.status_code == 408
    assert calls == ['cancel']
    assert ('touch', True) not in runtime.broker.events


def test_decode_wav_is_serialized_under_concurrency(runtime):
    with TestClient(provider.app):
        data = make_wav(0.2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            texts = list(pool.map(provider._decode_wav, [data, data, data]))
    assert texts == ["привіт світ"] * 3
    assert runtime.model.max_active == 1


def test_exactly_20_seconds_is_accepted(runtime):
    with TestClient(provider.app) as client:
        response = post(client, data=make_wav(20.0))
    assert response.status_code == 200
    assert response.json() == {"text": "привіт світ"}


def test_tiny_chunk_is_accepted(runtime):
    with TestClient(provider.app) as client:
        response = post(client, data=make_wav(0.02))
    assert response.status_code == 200
    assert response.json() == {"text": "привіт світ"}


def test_upload_over_1_mib_is_rejected(runtime):
    with TestClient(provider.app) as client:
        response = post(client, data=b"x" * (provider.MAX_UPLOAD_BYTES + 1))
    assert response.status_code == 413


def test_over_20_seconds_is_rejected(runtime):
    with TestClient(provider.app) as client:
        response = post(client, data=make_wav(21.0))
    assert response.status_code == 400


def test_wrong_model_is_rejected(runtime):
    with TestClient(provider.app) as client:
        response = post(client, model="whisper-large-v3")
    assert response.status_code == 400


@pytest.mark.parametrize('language,detected,probability', [(None, 'en', 0.97), ('ru', 'ru', 1.0)])
def test_large_v3_preserves_language_timing_and_releases_lease(runtime, monkeypatch, language, detected, probability):
    import json

    def decode(audio, **options):
        assert audio.read(4) == b'RIFF'
        assert options['language'] == language and options['vad_filter'] is False
        return iter([SimpleNamespace(text=' Привет', start=0.1, end=0.4)]), SimpleNamespace(language=detected, language_probability=probability)

    entry = FakeBroker(loader=lambda: SimpleNamespace(transcribe=decode))
    monkeypatch.setattr(provider, '_create_whisper_entry', lambda: entry, raising=False)
    with TestClient(provider.app) as client:
        response = client.post('/v1/audio/transcriptions', files={'file': ('clip.wav', make_wav())},
                               data={'model': 'large-v3', 'stream': 'true', 'vad_filter': 'false', **({'language': language} if language else {})})
        assert response.status_code == 200 and response.headers['content-type'].startswith('text/event-stream')
        delta, done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        assert (delta['delta'], delta['start'], delta['end']) == (' Привет', 0.1, 0.4)
        assert done['type'] == 'transcript.text.done' and done['served_model'] == 'large-v3'
        assert done['text'] == delta['delta']
        assert (done['language'], done['language_probability']) == (detected, probability)
        assert post(client).json() == {'text': 'привіт світ'}
    assert entry.model is None

def test_whisper_provider_forwards_decode_options(runtime, monkeypatch):
    seen = {}
    def decode(audio, **options):
        seen.update(options)
        return iter([]), SimpleNamespace(language='en', language_probability=1.0)
    monkeypatch.setattr(provider, '_create_whisper_entry', lambda: FakeBroker(loader=lambda: SimpleNamespace(transcribe=decode)))
    with TestClient(provider.app) as client:
        response = client.post('/v1/audio/transcriptions', files={'file': ('clip.wav', make_wav())}, data={
            'model': 'large-v3', 'stream': 'true', 'beam_size': '3', 'temperature': '0.4',
            'vad_filter': 'true', 'vad_parameters': '{"threshold": 0.7}',
            'condition_on_previous_text': 'true', 'initial_prompt': 'example',
            'no_speech_threshold': '0.3', 'log_prob_threshold': '-0.5',
            'compression_ratio_threshold': '1.8',
        })
    assert response.status_code == 200
    assert seen == {'language': None, 'beam_size': 3, 'temperature': 0.4,
                    'word_timestamps': False, 'condition_on_previous_text': True, 'initial_prompt': 'example',
                    'vad_filter': True, 'vad_parameters': {'threshold': 0.7},
                    'no_speech_threshold': 0.3, 'log_prob_threshold': -0.5,
                    'compression_ratio_threshold': 1.8}

def test_whisper_provider_vad_defaults_match_web(runtime, monkeypatch):
    seen = {}
    def decode(audio, **options):
        seen.update(options)
        return iter([]), SimpleNamespace(language='en', language_probability=1.0)
    monkeypatch.setattr(provider, '_create_whisper_entry', lambda: FakeBroker(loader=lambda: SimpleNamespace(transcribe=decode)))
    with TestClient(provider.app) as client:
        response = client.post('/v1/audio/transcriptions', files={'file': ('clip.wav', make_wav())},
                               data={'model': 'large-v3', 'stream': 'true'})
    assert response.status_code == 200
    assert seen['vad_parameters'] == {'threshold': 0.5, 'min_speech_duration_ms': 250,
                                      'min_silence_duration_ms': 700, 'speech_pad_ms': 200}


def test_wrong_response_format_is_rejected(runtime):
    with TestClient(provider.app) as client:
        response = post(client, response_format="verbose_json")
    assert response.status_code == 400


@pytest.mark.parametrize("kwargs", [
    {"channels": 2},
    {"rate": 8000},
    {"width": 1},
])
def test_unprepared_wav_is_rejected(runtime, kwargs):
    with TestClient(provider.app) as client:
        response = post(client, data=make_wav(**kwargs))
    assert response.status_code == 400


def test_empty_and_truncated_and_garbage_are_rejected(runtime):
    valid = make_wav(1.0)
    with TestClient(provider.app) as client:
        assert post(client, data=b"").status_code == 400
        assert post(client, data=b"RIFF").status_code == 400
        assert post(client, data=valid[:-100]).status_code == 400
        assert post(client, data=b"not a wav at all").status_code == 400


def test_broker_reservation_matches_main(runtime):
    with TestClient(provider.app):
        kwargs = runtime.broker.instances[0].kwargs
    assert kwargs["model_id"] == "whisper-gigaam-v3"
    assert kwargs["client_id"] == "gigaam-provider"
    assert kwargs["vram_mb"] == 2000
    assert kwargs["ttl_seconds"] == 120.0
    assert kwargs["cpu_capable"] is True
    assert kwargs["gpu_priority"] == 10


def test_lease_is_released_on_shutdown(runtime):
    with TestClient(provider.app) as client:
        assert runtime.broker.events == []
        assert post(client).status_code == 200
        assert runtime.broker.events == ["acquire", ("touch", True)]
    assert runtime.broker.events == ["acquire", ("touch", True), "release"]
    assert runtime.broker.instances[0].model is None
    assert runtime.broker.instances[0].current_device == "unloaded"


def test_startup_refuses_without_broker(monkeypatch):
    monkeypatch.setattr(provider, "ManagedModel", None)
    monkeypatch.setattr(provider, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    with pytest.raises(RuntimeError, match="cudabroker_client is required"):
        with TestClient(provider.app):
            pass


def test_startup_refuses_without_cuda(runtime, monkeypatch):
    monkeypatch.setattr(provider, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(RuntimeError, match="CUDA is required"):
        with TestClient(provider.app):
            pass


def test_mesh_worker_route_is_disabled_by_default(runtime, monkeypatch):
    monkeypatch.delenv("WHISPER_MESH_GIGAAM_WORKER", raising=False)
    with TestClient(provider.app) as client:
        assert client.post("/mesh/gigaam", json={}).status_code == 404
        assert runtime.broker.events == []


def test_mesh_worker_accepts_one_prepared_chunk(runtime, monkeypatch):
    import base64
    monkeypatch.setenv("WHISPER_MESH_GIGAAM_WORKER", "1")
    with TestClient(provider.app) as client:
        assert runtime.broker.events == []
        response = client.post("/mesh/gigaam", json={
            "model":"gigaam-v3", "audio_base64":base64.b64encode(make_wav()).decode()
        })
        assert response.status_code == 200
        assert response.json() == {"text": "привіт світ"}


def test_mesh_worker_rejects_wrong_model_bad_payload_and_oversize(runtime, monkeypatch):
    import base64
    monkeypatch.setenv("WHISPER_MESH_GIGAAM_WORKER", "1")
    good = base64.b64encode(make_wav()).decode()
    with TestClient(provider.app) as client:
        for payload in [
            {"model":"large-v3","audio_base64":good},
            {"model":"gigaam-v3","audio_base64":"bad!"},
            {"model":"gigaam-v3","audio_base64":good,"extra":True},
            {"model":"gigaam-v3","audio_base64":base64.b64encode(b"not WAV").decode()},
        ]:
            assert client.post("/mesh/gigaam", json=payload).status_code == 400
        assert client.post("/mesh/gigaam", json={
            "model":"gigaam-v3","audio_base64":base64.b64encode(b"x"*(provider.MAX_UPLOAD_BYTES+1)).decode()
        }).status_code == 413
        assert runtime.broker.events == []


def test_idle_gigaam_releases_then_reacquires(runtime, monkeypatch):
    with TestClient(provider.app) as client:
        assert post(client).status_code == 200
        assert runtime.broker.events.count("acquire") == 1
        monkeypatch.setattr(provider.state, "gigaam_last_used", provider.time.monotonic() - provider.TTL_SECONDS - 1)
        provider._release_idle_gigaam()
        assert runtime.broker.events.count("release") == 1
        assert runtime.broker.instances[0].model is None
        assert post(client).status_code == 200
        assert runtime.broker.events.count("acquire") == 2


def test_mesh_worker_forbids_cpu_fallback_and_legacy_multipart(runtime, monkeypatch):
    monkeypatch.setenv("WHISPER_MESH_GIGAAM_WORKER", "1")
    with TestClient(provider.app) as client:
        assert runtime.broker.instances[0].kwargs["cpu_capable"] is False
        assert runtime.broker.instances[0].kwargs["cpu_fallback"] is None
        assert post(client).status_code == 404
        assert runtime.broker.events == []
