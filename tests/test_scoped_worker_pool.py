"""The private job worker must not inherit the shared provider's standby pool."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import gigaam_provider as provider


class Entry:
    ready = False

    def acquire(self):
        self.ready = True

    def touch(self, **kwargs):
        pass

    def release(self):
        self.ready = False


@pytest.fixture
def shared_settings(monkeypatch):
    monkeypatch.setenv("MESHCOMPUTE_MODELS", str(Path(__file__).parents[1] / "deploy" / "models.json"))
    monkeypatch.delenv("WHISPER_STT_ONLY", raising=False)
    monkeypatch.setattr(provider, "state", provider._ProviderState())
    monkeypatch.setattr(provider, "_create_entry", Entry)
    monkeypatch.setattr(provider, "_create_cpu_entry", lambda name: Entry())
    monkeypatch.setattr(provider, "_create_whisper_entry", Entry)


def test_scoped_worker_does_not_start_shared_provider_models(shared_settings, monkeypatch):
    monkeypatch.setenv("WHISPER_MESH_GIGAAM_WORKER", "1")
    with TestClient(provider.app) as client:
        assert set(provider.state.pool.entries) == {provider.MODEL_NAME}
        assert provider.state.pool.setting(provider.MODEL_NAME).standby == ()
        assert provider.state.pool._standbys_loaded.wait(3)
        health = client.get("/health").json()
        assert health["loaded"] == []
        assert health["standby_ms"] == {}


def test_loopback_provider_retains_shared_standby_pool(shared_settings, monkeypatch):
    monkeypatch.delenv("WHISPER_MESH_GIGAAM_WORKER", raising=False)
    with TestClient(provider.app):
        assert set(provider.state.pool.entries) == {"gigaam-v3", "large-v3", "gigaam-v3-cpu", "base-cpu"}
        assert provider.state.pool.setting(provider.MODEL_NAME).standby == ("gigaam-v3-cpu",)
        assert provider.state.pool._standbys_loaded.wait(3)
