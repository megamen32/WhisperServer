"""Consumer side of the large-v3 compute mesh: prepared chunks over provider SSE.

When WHISPER_COMPUTE_URL is set, Whisper large-v3 web decoding is delegated to
the mesh provider's SSE /v1/audio/transcriptions (compute_client.HTTPClient):
always through prepared 20s WAV chunks (GigaAMChunkPlan), exactly one WAV per
chunk sent as model large-v3. The raw recording is never sent. Segment
timestamps are the chunk offset plus the provider event end, so split
timestamps stay globally true; VAD shapes the chunk plan exactly as locally.

The provider receives language, the VAD flag and cache=false. Beam size,
temperature and no-speech/log-prob/compression thresholds stay at provider
defaults; initial_prompt is not accepted by the mesh path. Unsupported by the
provider SSE: word timestamps and diarization (no word-level events). main.py
routes requests needing words or diarization to the exact local path instead of
degrading them; anything else unsupported is accepted, not silently dropped.

Unknown call outcomes raise; there is no replay, no local fallback, and no
re-entry into the local web decode, so a provider serving with
WHISPER_COMPUTE_URL set cannot recurse (main.py excludes provider-surface
requests from mesh routing).
"""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

from transcription_types import ParakeetInfo, ParakeetSegment

MESH_WHISPER_MODEL = "large-v3"
MESH_INPUT_LIMIT_BYTES = 1024 * 1024
MESH_RESPONSE_LIMIT_BYTES = 1024 * 1024
MESH_TIMEOUT_SECONDS = 115.0


def is_mesh_whisper(model_name: str) -> bool:
    """True when this model decodes through the mesh; reads env only, never torch."""
    return model_name == MESH_WHISPER_MODEL and bool(os.getenv("WHISPER_COMPUTE_URL"))


def _collect_events(stream):
    """Drain the async provider stream from synchronous decode paths."""
    async def collect():
        return [event async for event in stream]

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(collect())
    # Already inside a running loop; a decode path here is synchronous.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, collect()).result()


class RemoteWhisperModel:
    """WhisperModel contract (transcribe -> (segments, info)) over the mesh SSE API.

    Receives only small prepared 20s WAV chunks; the raw recording is never
    read here. The client rejects oversized input at the boundary.
    """

    # The web preview/chunk-plan paths stay on local models; the mesh serves
    # whole jobs through the standard transcribe contract only.
    supports_audio_chunks = False

    def __init__(self, client):
        self._client = client

    def _decode_chunk_events(self, chunk_path: str, language: str | None, vad_filter: bool) -> tuple[str, float, dict]:
        from compute_client import Audio, StreamAudio

        with open(chunk_path, "rb") as handle:
            data = handle.read()
        audio = Audio(filename=os.path.basename(chunk_path), data=data, model=MESH_WHISPER_MODEL)
        deltas: list[tuple[str, float]] = []
        done = None
        for event in _collect_events(self._client.transcribe_stream(
                StreamAudio(audio, language, vad_filter=bool(vad_filter), cache=False))):
            if done is not None:
                raise RuntimeError("Unexpected event after transcription completed")
            kind = event.get("type")
            if kind == "transcript.text.delta":
                deltas.append((str(event.get("delta") or ""), float(event.get("end") or 0.0)))
            elif kind == "transcript.text.done":
                done = event
            else:
                raise RuntimeError("Unexpected transcription response")
        if not done or done.get("served_model") != MESH_WHISPER_MODEL:
            raise RuntimeError("Incomplete transcription or wrong model")
        text = "".join(delta for delta, _ in deltas)
        if text != str(done.get("text") or ""):
            raise RuntimeError("Incomplete transcription or wrong model")
        end = deltas[-1][1] if deltas else 0.0
        return text, end, done

    def transcribe(self, audio_path: str, *, language: str | None = None,
                   vad_filter: bool = False, vad_parameters: dict | None = None,
                   word_timestamps: bool = False, **_: Any) -> tuple[Iterable[ParakeetSegment], ParakeetInfo]:
        if word_timestamps:
            # main.py routes word requests to the exact local path; this is a
            # tripwire against silently dropping word timestamps.
            raise RuntimeError("The mesh provider does not serve word timestamps")
        from gigaam_backend import SAMPLE_RATE, GigaAMChunkPlan

        plan = GigaAMChunkPlan(audio_path, vad_filter=vad_filter, vad_parameters=vad_parameters)
        chunks = iter(enumerate(plan.chunks))
        first = None
        try:
            for index, (chunk_start, chunk_end) in chunks:
                text, event_end, metadata = self._decode_chunk_events(plan.write_chunk(index), language, vad_filter)
                if text.strip():
                    first = (chunk_start, text, event_end, metadata)
                    break
        except BaseException:
            plan.close()
            raise
        metadata = first[3] if first else {}
        detected = metadata.get("language")
        detected = detected.strip() if isinstance(detected, str) else ""
        info = ParakeetInfo(language=language or detected or "unknown",
                            language_probability=1.0 if language else (metadata.get("language_probability") or 0.0) if detected else 0.0)

        def decode_segments():
            try:
                if first:
                    chunk_start, text, event_end, _ = first
                    yield ParakeetSegment(start=chunk_start / SAMPLE_RATE,
                                          end=chunk_start / SAMPLE_RATE + event_end, text=text.strip())
                for index, (chunk_start, chunk_end) in chunks:
                    text, event_end, _ = self._decode_chunk_events(
                        plan.write_chunk(index), language, vad_filter)
                    text = text.strip()
                    if text:
                        yield ParakeetSegment(
                            start=chunk_start / SAMPLE_RATE,
                            end=chunk_start / SAMPLE_RATE + event_end,
                            text=text)
            finally:
                plan.close()

        return decode_segments(), info


def create_remote_whisper_entry():
    """Remote-backed Whisper entry, or None when WHISPER_COMPUTE_URL is unset."""
    base_url = os.getenv("WHISPER_COMPUTE_URL")
    if not base_url:
        return None
    api_key = os.getenv("WHISPER_COMPUTE_TOKEN")
    if not api_key:
        raise RuntimeError("WHISPER_COMPUTE_URL is set but WHISPER_COMPUTE_TOKEN is missing")
    from compute_client import HTTPOptions, HTTPClient

    options = HTTPOptions(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=MESH_TIMEOUT_SECONDS,
        max_input_bytes=MESH_INPUT_LIMIT_BYTES,
        max_response_bytes=MESH_RESPONSE_LIMIT_BYTES,
    )
    return RemoteWhisperModel(HTTPClient(options))
