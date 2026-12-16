"""Tests for model selection and the public model registry contract."""

import main
from model_registry import MODEL_PRIORITY, MODEL_SUPERSEDES, WHISPER_MODEL_IDS


def test_parakeet_is_advertised_as_a_local_model():
    """The model list source must expose Parakeet to API clients."""
    assert "parakeet-v3" in MODEL_PRIORITY
    assert "gigaam-v3" in MODEL_PRIORITY


def test_large_v3_can_serve_large_v2_and_tiny_can_use_base():
    """Cover the explicit compatibility rules requested by the API contract."""
    assert "large-v2" in MODEL_SUPERSEDES["large-v3"]
    assert "tiny" in MODEL_SUPERSEDES["base"]


def test_large_v3_is_the_strongest_automatic_whisper_model():
    """Automatic Whisper selection must prefer Large V3 over legacy variants."""
    assert WHISPER_MODEL_IDS[-1] == "large-v3"
    assert "parakeet-v3" not in WHISPER_MODEL_IDS
    assert "gigaam-v3" not in WHISPER_MODEL_IDS


def test_cpu_model_loading_bypasses_broker_when_cuda_is_unavailable(monkeypatch):
    """A missing GPU must not leave CPU requests waiting for a broker lease."""
    class UnexpectedManagedModel:
        def __init__(self, *args, **kwargs):
            raise AssertionError("CPU loading must bypass ManagedModel")

    monkeypatch.setattr(main, "ManagedModel", UnexpectedManagedModel)
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        main,
        "_load_model",
        lambda model_name, device, compute_type: (model_name, device, compute_type),
    )

    assert main._create_model_entry("large-v3") == ("large-v3", "cpu", "int8")


def test_gpu_model_loading_fails_closed_when_broker_client_is_missing(monkeypatch):
    """A missing broker client must never create an unmanaged GPU model."""
    monkeypatch.setattr(main, "ManagedModel", None)
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        main,
        "_load_model",
        lambda model_name, device, compute_type: (model_name, device, compute_type),
    )

    import pytest

    with pytest.raises(RuntimeError, match="cudabroker_client is required"):
        main._create_model_entry("large-v3")


def test_openai_alias_uses_cpu_fallback_without_cuda(monkeypatch):
    """The automatic alias must select a responsive CPU model without a GPU."""
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(main, "CPU_FALLBACK_MODEL", "small")

    assert main._select_openai_whisper_model({}) == "small"


def test_whisper_resolves_and_reads_weights_before_the_gpu_lease(monkeypatch, tmp_path):
    events = []
    class Managed:
        def __init__(self, loader, **options):
            self.loader = loader

        def acquire(self):
            events.append('lease')
            return self.loader()

        def release(self):
            pass

    def resolve(name, **kwargs):
        events.append(name)
        return str(tmp_path)

    monkeypatch.setattr(main, 'ManagedModel', Managed)
    monkeypatch.setattr(main.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr('faster_whisper.utils.download_model', resolve)
    monkeypatch.setattr(main, 'WhisperModel', lambda path, **kwargs: events.append(path))
    entry = main._create_model_entry('large-v3')
    import pytest
    with pytest.raises(FileNotFoundError):
        entry.acquire()
    assert 'lease' not in events
    events.clear()
    (tmp_path / 'model.bin').write_bytes(b'weights')
    entry.acquire()
    assert events == ['large-v3', 'lease', str(tmp_path)]
