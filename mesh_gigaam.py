"""Consumer side of the gigaam-v3 compute mesh: a thin compute_client binding.

When WHISPER_COMPUTE_URL is set, GigaAM-v3 decoding is delegated to the mesh:
always through prepared 20s WAV chunks (even without VAD or speaker turns),
exactly one WAV per chunk sent as model gigaam-v3 through
compute_client.HTTPClient. The raw recording is never sent. The original
GigaAMModel wrapper is reused, so chunk boundaries, VAD, speaker turns,
timestamps, previews, streaming, durable checkpoints and the model revision
stay unchanged. Unknown call outcomes raise; there is no replay and no local
fallback.
"""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

MESH_MODEL = "gigaam-v3"
MESH_INPUT_LIMIT_BYTES = 1024 * 1024
MESH_RESPONSE_LIMIT_BYTES = 1024 * 1024
MESH_TIMEOUT_SECONDS = 300.0  # a cold model load on a busy disk can take over 115 s


def _run_coroutine(coroutine):
    """Await the async SDK call from synchronous decode paths."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    # Already inside a running loop; a decode path here is synchronous.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


class ComputeTranscribe:
    """GigaAMModel contract (transcribe(path) -> str) over the mesh transcribe API.

    Receives only small prepared 20s WAV chunks (<=640 KB); the raw recording is
    never read here. The client rejects oversized input at the boundary.
    """

    def __init__(self, client):
        self._client = client

    def transcribe(self, audio_path: str) -> str:
        from compute_client import Audio

        with open(audio_path, "rb") as handle:
            data = handle.read()
        audio = Audio(filename=os.path.basename(audio_path), data=data, model=MESH_MODEL)
        return str(_run_coroutine(self._client.transcribe(audio)) or "")


def is_mesh_decode(model_name: str) -> bool:
    """True when this model decodes through the mesh; reads env only, never torch."""
    return model_name == MESH_MODEL and bool(_mesh_settings()[0])


def _mesh_settings():
    # GigaAM can use the scheduler while explicit large-v3/diarization keep
    # their existing provider. Never send the legacy key to a different URL.
    if os.getenv("WHISPER_GIGAAM_MESH_URL"):
        return os.getenv("WHISPER_GIGAAM_MESH_URL"), os.getenv("WHISPER_GIGAAM_MESH_TOKEN"), "WHISPER_GIGAAM_MESH_TOKEN"
    return os.getenv("WHISPER_COMPUTE_URL"), os.getenv("WHISPER_COMPUTE_TOKEN"), "WHISPER_COMPUTE_TOKEN"


def create_remote_model_entry():
    """Remote-backed GigaAMModel entry, or None when WHISPER_COMPUTE_URL is unset."""
    base_url, api_key, token_env = _mesh_settings()
    if not base_url:
        return None
    if not api_key:
        raise RuntimeError(f"GigaAM mesh URL is set but {token_env} is missing")
    from compute_client import HTTPOptions, HTTPClient
    from gigaam_backend import GigaAMModel

    options = HTTPOptions(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=MESH_TIMEOUT_SECONDS,
        max_input_bytes=MESH_INPUT_LIMIT_BYTES,
        max_response_bytes=MESH_RESPONSE_LIMIT_BYTES,
    )
    entry = GigaAMModel(ComputeTranscribe(HTTPClient(options)))
    entry.prepared_only = True
    return entry
