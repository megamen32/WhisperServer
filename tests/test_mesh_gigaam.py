"""Remote GigaAM-v3 consumer: thin compute_client binding behind the existing model contract."""

import os
import sys
import types
import wave
from dataclasses import dataclass

import numpy as np
import pytest

from gigaam_backend import GigaAMModel
import gigaam_backend
import mesh_gigaam
import main
from mesh_gigaam import create_remote_model_entry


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


class StubHTTPClient:
    """Mirrors compute_client.HTTPClient where mesh_gigaam touches its contract."""

    created: list = []
    script: list = []

    def __init__(self, options):
        self.options = options
        self.last_audio = None
        self.sent_audios = []
        StubHTTPClient.created.append(self)

    async def transcribe(self, audio):
        assert isinstance(audio, StubAudio)
        if len(audio.data) > self.options.max_input_bytes:
            raise ValueError("invalid or oversized audio")
        self.last_audio = audio
        self.sent_audios.append(audio)
        action = StubHTTPClient.script.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


@pytest.fixture(autouse=True)
def reset_stub_client():
    StubHTTPClient.created.clear()
    StubHTTPClient.script.clear()
    yield
    StubHTTPClient.created.clear()
    StubHTTPClient.script.clear()


@pytest.fixture
def stub_compute_client(monkeypatch):
    module = types.ModuleType("compute_client")
    module.HTTPOptions = StubHTTPOptions
    module.Audio = StubAudio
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
        out.setframerate(gigaam_backend.SAMPLE_RATE)
        out.writeframes(np.zeros(int(seconds * gigaam_backend.SAMPLE_RATE), dtype=np.int16).tobytes())
    return str(path)


def test_absent_env_is_no_change(monkeypatch):
    no_env(monkeypatch)
    assert create_remote_model_entry() is None


def test_url_without_token_is_required_failure(monkeypatch):
    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    monkeypatch.delenv("WHISPER_COMPUTE_TOKEN", raising=False)
    with pytest.raises(RuntimeError) as exc:
        create_remote_model_entry()
    assert "WHISPER_COMPUTE_TOKEN" in str(exc.value)


def test_entry_binds_installed_client_with_mesh_limits(stub_compute_client, mesh_env):
    entry = create_remote_model_entry()

    assert isinstance(entry, GigaAMModel)
    assert isinstance(entry._model, mesh_gigaam.ComputeTranscribe)
    assert len(StubHTTPClient.created) == 1
    options = StubHTTPClient.created[0].options
    assert isinstance(options, StubHTTPOptions)
    assert options.base_url == "http://mesh.example"
    assert options.api_key == "mesh-token"
    assert options.timeout_seconds == mesh_gigaam.MESH_TIMEOUT_SECONDS == 115.0
    assert options.max_input_bytes == mesh_gigaam.MESH_INPUT_LIMIT_BYTES == 1024 * 1024
    assert options.max_response_bytes == mesh_gigaam.MESH_RESPONSE_LIMIT_BYTES == 1024 * 1024


def test_transcribe_sends_exactly_one_wav_per_20s_chunk(tmp_path, monkeypatch, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "long.wav", 42)
    monkeypatch.setattr(gigaam_backend, "decode_audio", lambda *a, **k: np.zeros(42 * gigaam_backend.SAMPLE_RATE, dtype=np.float32))
    StubHTTPClient.script.append("текст 1")
    StubHTTPClient.script.append("текст 2")
    StubHTTPClient.script.append("текст 3")
    entry = create_remote_model_entry()

    segments, info = entry.transcribe(path, vad_filter=False)
    segments = list(segments)

    client = StubHTTPClient.created[0]
    sent = client.sent_audios
    assert len(sent) == 3
    for audio in sent:
        assert audio.model == "gigaam-v3"
        assert audio.filename == os.path.basename(audio.filename)
        assert len(audio.data) <= client.options.max_input_bytes
        assert audio.data[:4] == b"RIFF"  # a complete WAV, one per chunk
    assert segments[0].start == 0
    assert segments[-1].end == 42
    assert "".join(s.text for s in segments) == "текст 1текст 2текст 3"
    assert info.language == "ru"


def test_23s_no_vad_still_uses_prepared_chunks(tmp_path, monkeypatch, stub_compute_client, mesh_env):
    # 23s WAV is 736 KB, under the 1 MiB HTTP input limit, but the provider is
    # WAV-only and chunk-bounded: it must still go through prepared 20s chunks.
    path = write_wav(tmp_path / "medium.wav", 23)
    monkeypatch.setattr(gigaam_backend, "decode_audio", lambda *a, **k: np.zeros(23 * gigaam_backend.SAMPLE_RATE, dtype=np.float32))
    StubHTTPClient.script.extend(["раз", "два"])
    entry = create_remote_model_entry()

    assert entry.prepared_only is True
    segments, _ = entry.transcribe(path, vad_filter=False)
    segments = list(segments)

    sent = StubHTTPClient.created[0].sent_audios
    assert len(sent) == 2  # prepared 20s chunks, never the raw recording
    assert len(StubHTTPClient.created) == 1
    for audio in sent:
        assert audio.model == "gigaam-v3"
        assert audio.data[:4] == b"RIFF"
        assert len(audio.data) <= 1024 * 1024
    assert segments[0].start == 0
    assert segments[-1].end == 23
    assert "".join(s.text for s in segments) == "раздва"


def test_short_non_wav_fixture_is_decoded_not_sent_raw(tmp_path, monkeypatch, stub_compute_client, mesh_env):
    raw_mp3 = b"\xff\xfb\x90\x44" + b"\x00" * 512  # any short non-WAV container
    path = tmp_path / "short.mp3"
    path.write_bytes(raw_mp3)
    monkeypatch.setattr(gigaam_backend, "decode_audio", lambda *a, **k: np.zeros(gigaam_backend.SAMPLE_RATE, dtype=np.float32))
    StubHTTPClient.script.append("готово")
    entry = create_remote_model_entry()

    segments, _ = entry.transcribe(str(path), vad_filter=False)
    assert "".join(s.text for s in segments) == "готово"

    sent = StubHTTPClient.created[0].sent_audios
    assert len(sent) == 1
    assert sent[0].data[:4] == b"RIFF"  # decoded WAV chunk, never the mp3 bytes
    assert sent[0].data != raw_mp3


def test_remote_unknown_failure_has_no_local_fallback(tmp_path, monkeypatch, stub_compute_client, mesh_env):
    path = write_wav(tmp_path / "fail.wav", 2)
    monkeypatch.setattr(gigaam_backend, "decode_audio", lambda *a, **k: np.zeros(2 * gigaam_backend.SAMPLE_RATE, dtype=np.float32))
    StubHTTPClient.script.append(RuntimeError("outcome unknown"))
    entry = create_remote_model_entry()
    segments, _ = entry.transcribe(path, vad_filter=False)
    with pytest.raises(RuntimeError):
        list(segments)


def test_standalone_model_keeps_direct_whole_file_decode(tmp_path, monkeypatch):
    # prepared_only defaults to False: the standalone contract is unchanged.
    no_env(monkeypatch)
    monkeypatch.setattr(gigaam_backend, "decode_audio", lambda *a, **k: np.zeros(2 * gigaam_backend.SAMPLE_RATE, dtype=np.float32))
    received = []

    class FakeDirect:
        def transcribe(self, audio_path):
            received.append(audio_path)
            return "целиком"

    model = GigaAMModel(FakeDirect())
    assert model.prepared_only is False
    segments, _ = model.transcribe("whole.wav", vad_filter=False)
    assert [s.text for s in segments] == ["целиком"]
    assert received == ["whole.wav"]  # the raw path went straight to the model


def test_is_mesh_decode_is_env_only(monkeypatch):
    no_env(monkeypatch)
    assert mesh_gigaam.is_mesh_decode("gigaam-v3") is False
    monkeypatch.setenv("WHISPER_COMPUTE_URL", "http://mesh.example")
    assert mesh_gigaam.is_mesh_decode("gigaam-v3") is True
    assert mesh_gigaam.is_mesh_decode("tiny") is False


def test_ensure_vram_guard_precedes_torch_for_mesh(stub_compute_client, mesh_env, monkeypatch):
    class ForbiddenTorch:
        class cuda:
            @staticmethod
            def is_available():
                raise AssertionError("torch must not be initialized for mesh decode")

    monkeypatch.setattr(main, "torch", ForbiddenTorch)
    assert main.ensure_vram_for_model("gigaam-v3", {}) is None


def test_create_model_entry_remote_precedes_any_torch_init(stub_compute_client, mesh_env, monkeypatch):
    class ForbiddenTorch:
        class cuda:
            @staticmethod
            def is_available():
                raise AssertionError("torch must not be initialized for the remote gigaam-v3 entry")

    monkeypatch.setattr(main, "torch", ForbiddenTorch)
    entry = main._create_model_entry("gigaam-v3")
    assert isinstance(entry, GigaAMModel)
    assert isinstance(entry._model, mesh_gigaam.ComputeTranscribe)


def test_create_model_entry_untouched_without_env(stub_compute_client, monkeypatch):
    no_env(monkeypatch)

    class FakeTorch:
        class cuda:
            @staticmethod
            def is_available():
                return False

    marker = object()

    class FakeGigaAM:
        @classmethod
        def from_pretrained(cls, device):
            return marker

    monkeypatch.setattr(main, "torch", FakeTorch)
    monkeypatch.setattr(main, "GigaAMModel", FakeGigaAM)
    assert main._create_model_entry("gigaam-v3") is marker


def test_gigaam_specific_mesh_does_not_change_other_models(monkeypatch, stub_compute_client, mesh_env):
    from mesh_whisper import is_mesh_whisper
    monkeypatch.setenv("WHISPER_GIGAAM_MESH_URL", "https://new-gateway.invalid")
    monkeypatch.setenv("WHISPER_GIGAAM_MESH_TOKEN", "specific-token")
    assert mesh_gigaam.is_mesh_decode("gigaam-v3")
    assert not mesh_gigaam.is_mesh_decode("large-v3")
    assert is_mesh_whisper("large-v3")
    create_remote_model_entry()
    assert StubHTTPClient.created[0].options.base_url == "https://new-gateway.invalid"
    assert StubHTTPClient.created[0].options.api_key == "specific-token"


def test_gigaam_specific_url_does_not_leak_legacy_token(monkeypatch, mesh_env):
    monkeypatch.setenv("WHISPER_GIGAAM_MESH_URL", "https://new-gateway.invalid")
    monkeypatch.delenv("WHISPER_GIGAAM_MESH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="WHISPER_GIGAAM_MESH_TOKEN"):
        create_remote_model_entry()
