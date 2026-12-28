"""While large-v3 loads, a CPU model of the settings file answers at once."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gigaam_provider as provider
import mesh_whisper
from test_gigaam_provider import FakeBroker, FakeModel, make_wav, runtime  # noqa: F401

SETTINGS = {"models": {
    "large-v3": {"keep_in_ram": True, "standby": ["gigaam-v3-cpu", "base-cpu"], "standby_after_ms": 50},
    "gigaam-v3-cpu": {"device": "cpu"}, "base-cpu": {"device": "cpu"}}}


@pytest.fixture
def client(runtime, monkeypatch, tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps(SETTINGS))
    monkeypatch.setenv("MESHCOMPUTE_MODELS", str(path))
    gate = threading.Event()

    class Broker(FakeBroker):
        ready = property(lambda self: self.current_device == "cuda")

        def reserve(self):
            return self.ready

        def acquire(self, **kwargs):
            if self.kwargs["model_id"] == "mesh-whisper-large-v3":
                assert gate.wait(10)
            return super().acquire(**kwargs)

    class Whisper:
        spoken = "ru"

        def __init__(self, name, device, **kwargs):
            self.name, self.device = name, device
            self.model = SimpleNamespace(unload_model=lambda to_cpu: None, load_model=lambda: None)

        def detect_language(self, audio):
            return self.spoken, 0.9, []

        def transcribe(self, audio, language=None, **options):
            segment = SimpleNamespace(text=f" from {self.name} on {self.device}", start=0.0, end=0.4, words=[])
            return iter([segment]), SimpleNamespace(language=language or self.spoken, language_probability=0.9)

    monkeypatch.setattr(provider, "ManagedModel", Broker)
    monkeypatch.setattr(provider, "prepare_whisper", lambda name: name)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", SimpleNamespace(decode_audio=lambda *a, **k: []))
    with TestClient(provider.app) as client:
        client.gate, client.Whisper = gate, Whisper
        for _ in range(100):
            if {"gigaam-v3-cpu", "base-cpu"} <= set(client.get("/health").json()["loaded"]):
                break
            time.sleep(0.02)
        try:
            yield client
        finally:
            gate.set()


def ask(client, **fields):
    response = client.post("/v1/audio/transcriptions", data={"model": "large-v3", "stream": "true", **fields},
                           files={"file": ("a.wav", make_wav(), "audio/wav")})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_health_tells_the_gateway_that_a_standby_can_answer(client):
    assert client.get("/health").json()["standby_ms"] == {"large-v3": 50}


def test_russian_is_answered_by_gigaam_and_the_rest_by_a_small_whisper(client):
    started = time.time()
    done = ask(client, language="ru")[-1]
    assert (done["served_model"], done["requested_model"], done["text"]) == ("gigaam-v3-cpu", "large-v3", "привіт світ")
    assert ask(client)[-1]["served_model"] == "gigaam-v3-cpu"  # the language is heard
    client.Whisper.spoken = "en"
    assert ask(client)[-1]["served_model"] == "base-cpu"
    assert ask(client, language="en")[-1]["text"] == " from base on cpu"
    assert time.time() - started < 5


def test_large_answers_as_soon_as_it_is_loaded(client):
    assert ask(client, language="ru")[-1]["served_model"] == "gigaam-v3-cpu"
    client.gate.set()
    provider.state.pool._loading["large-v3"].join(5)
    done = ask(client, language="ru")[-1]
    assert done["served_model"] == "large-v3" and "requested_model" not in done


def test_word_timestamps_wait_for_large(client):
    threading.Timer(0.4, client.gate.set).start()
    assert ask(client, language="ru", word_timestamps="true")[-1]["served_model"] == "large-v3"


class Client:
    def __init__(self, done):
        self.done = done

    async def transcribe_stream(self, request):
        yield {"type": "transcript.text.delta", "delta": "да", "start": 0.0, "end": 0.5}
        yield {"type": "transcript.text.done", "text": "да", "language": "ru", **self.done}


@pytest.mark.parametrize("done, standby", [
    ({"served_model": "large-v3"}, None),
    ({"served_model": "gigaam-v3-cpu", "requested_model": "large-v3"}, "gigaam-v3-cpu"),
])
def test_the_site_knows_which_model_answered(monkeypatch, tmp_path, done, standby):
    monkeypatch.setitem(sys.modules, "compute_client", SimpleNamespace(
        Audio=lambda **k: SimpleNamespace(**k), StreamAudio=lambda *a, **k: None))
    path = tmp_path / "a.wav"
    path.write_bytes(make_wav())
    model = mesh_whisper.RemoteWhisperModel(Client(done))
    assert [e["type"] for e in model._chunk_events(str(path), "ru", False, {})][-1] == "transcript.text.done"
    assert model.standby_model == standby


def test_an_unasked_substitution_is_still_refused(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "compute_client", SimpleNamespace(
        Audio=lambda **k: SimpleNamespace(**k), StreamAudio=lambda *a, **k: None))
    path = tmp_path / "a.wav"
    path.write_bytes(make_wav())
    with pytest.raises(RuntimeError):
        list(mesh_whisper.RemoteWhisperModel(Client({"served_model": "tiny"}))._chunk_events(str(path), "ru", False, {}))
