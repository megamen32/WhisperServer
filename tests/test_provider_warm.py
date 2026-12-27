"""Warm-up before a call: load the speech models and hold them on the GPU."""
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gigaam_provider as provider
from test_gigaam_provider import FakeBroker, post, runtime  # noqa: F401


@pytest.fixture
def client(runtime, monkeypatch):
    def hold(self, seconds):
        assert self.current_device == "cuda"
        self.held_until = max(getattr(self, "held_until", 0), time.time() + seconds)
        type(self).events.append(("hold", seconds))
        return self.held_until

    monkeypatch.setattr(FakeBroker, "hold", hold, raising=False)
    monkeypatch.setattr(FakeBroker, "held", property(lambda self: time.time() < getattr(self, "held_until", 0)),
                        raising=False)
    monkeypatch.setattr(provider, "prepare_whisper", lambda name: name)
    decoded = []

    class Whisper:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, language=None, **options):
            decoded.append(options)
            return iter(()), SimpleNamespace(language=language, language_probability=1.0)

    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    with TestClient(provider.app) as client:
        client.decoded = decoded
        yield client


def test_warm_loads_both_models_and_holds_them_two_minutes_by_default(client):
    before = time.time()
    response = client.post("/v1/warm", json={})
    assert response.status_code == 200
    models = response.json()["models"]
    assert set(models) == {"gigaam-v3", "large-v3"}
    for state in models.values():
        assert state["device"] == "cuda"
        assert state["held_until"] >= before + 120
    assert len(client.decoded) == 1


def test_every_hold_starts_when_the_answer_is_ready(client, monkeypatch):
    prepare = provider.prepare_whisper
    monkeypatch.setattr(provider, "prepare_whisper", lambda name: (time.sleep(0.3), prepare(name))[1])
    models = client.post("/v1/warm", json={}).json()["models"]
    answered = time.time()
    for state in models.values():
        assert state["held_until"] >= answered + 120 - 0.2


def test_warm_one_model_for_a_chosen_time(client):
    response = client.post("/v1/warm", json={"models": ["gigaam-v3"], "hold_seconds": 600})
    assert response.json()["models"]["gigaam-v3"]["held_until"] > time.time() + 590
    assert client.decoded == []
    assert provider.state.whisper is None


@pytest.mark.parametrize("body", [
    {"models": []}, {"models": ["tiny"]}, {"hold_seconds": 0}, {"hold_seconds": provider.MAX_HOLD_SECONDS + 1},
])
def test_warm_rejects_bad_requests_without_loading(client, body):
    before = FakeBroker.events.count("acquire")
    assert client.post("/v1/warm", json=body).status_code == 422
    assert FakeBroker.events.count("acquire") == before


def test_warm_reports_a_card_it_could_not_get(client, monkeypatch):
    def refuse(self, **kwargs):
        raise RuntimeError("acquisition queued")

    monkeypatch.setattr(FakeBroker, "acquire", refuse)
    assert client.post("/v1/warm", json={"models": ["large-v3"]}).status_code == 503


def test_idle_release_waits_for_the_hold(client):
    if not hasattr(provider, "_release_idle_gigaam"):
        pytest.skip("this version leaves idle unloading to the broker")
    client.post("/v1/warm", json={"models": ["gigaam-v3"]})
    provider.state.gigaam_last_used = time.monotonic() - provider.TTL_SECONDS - 1
    provider._release_idle_gigaam()
    assert provider.state.entry.current_device == "cuda"
    provider.state.entry.held_until = 0
    provider._release_idle_gigaam()
    assert provider.state.entry.current_device == "unloaded"
