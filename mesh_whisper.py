"""Consumer side of the large-v3 compute mesh: prepared chunks over provider SSE.

When WHISPER_COMPUTE_URL is set, Whisper large-v3 web decoding is delegated to
the mesh provider's SSE /v1/audio/transcriptions (compute_client.HTTPClient):
always through prepared 20s WAV chunks (GigaAMChunkPlan), exactly one WAV per
chunk sent as model large-v3. The raw recording is never sent. Segment
timestamps are the chunk offset plus the provider event end, so split
timestamps stay globally true; VAD shapes the chunk plan exactly as locally.

The provider receives language, VAD and decode options, with cache=false.
Requested word timestamps are validated and offset into the original audio.

Unknown call outcomes raise; there is no replay, no local fallback, and no
re-entry into the local web decode; the provider runs a separate app.
"""
from __future__ import annotations

import asyncio
import os
import math
import queue
import threading
import time
from types import SimpleNamespace
from contextlib import closing
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable
from uuid import uuid4

from transcription_types import ParakeetInfo, ParakeetSegment, ParakeetWord

# Emitted only after the provider's final event has been validated and its stream closed.
CHUNK_COMPLETE = object()


@dataclass(frozen=True)
class ProviderWait:
    ready: Callable[[], bool]
    in_flight: bool = False


def provider_wait(ready, *, in_flight=False):
    # Revisit a quiet stream or occupied slot to observe cancellation, too.
    poll_at = time.monotonic() + .05
    return ProviderWait(lambda: ready() or time.monotonic() >= poll_at, in_flight)


MESH_WHISPER_MODEL = "large-v3"
MESH_INPUT_LIMIT_BYTES = 1024 * 1024
MESH_RESPONSE_LIMIT_BYTES = 1024 * 1024
MESH_TIMEOUT_SECONDS = 300.0  # a cold model load on a busy disk can take over 115 s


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

def _stream_events(stream, check_cancel, *, cooperative=False):
    check_cancel()
    events = queue.Queue()
    ready = threading.Event()
    state = {}
    async def consume():
        state['loop'] = asyncio.get_running_loop()
        state['task'] = asyncio.current_task()
        ready.set()
        try:
            async for event in stream:
                events.put((event, None))
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            events.put((None, exc))
        finally:
            try:
                await stream.aclose()
            except BaseException as exc:
                events.put((None, exc))
            finally:
                events.put((None, None))
    thread = threading.Thread(target=lambda: asyncio.run(consume()), daemon=True)
    thread.start()
    ready.wait()
    try:
        while True:
            check_cancel()
            try:
                event, error = events.get(timeout=0 if cooperative else .05)
            except queue.Empty:
                if cooperative:
                    yield provider_wait(lambda: not events.empty(), in_flight=True)
                continue
            if error is not None:
                raise error
            if event is None:
                break
            yield event
    finally:
        if thread.is_alive():
            try:
                state['loop'].call_soon_threadsafe(state['task'].cancel)
            except RuntimeError:
                pass
        thread.join()


def _wait_for_slot(slot, check_cancel):
    while slot is not None:
        check_cancel()
        if slot.acquire(blocking=False):
            return
        yield provider_wait(lambda: not slot.locked())


class RemoteWhisperModel:
    """WhisperModel contract (transcribe -> (segments, info)) over the mesh SSE API.

    Receives only small prepared 20s WAV chunks; the raw recording is never
    read here. The client rejects oversized input at the boundary.
    """

    # GigaAM's preview/checkpoint API is distinct from Whisper's decode steps.
    supports_audio_chunks = False
    # The CPU model that answered a part of this job while large-v3 was loading.
    standby_model = None

    def __init__(self, client):
        self._client = client

    def _chunk_events(self, chunk_path: str, language: str | None, vad_filter: bool, options: dict,
                      check_cancel=None, *, cooperative=False):
        from compute_client import Audio, StreamAudio

        with open(chunk_path, "rb") as handle:
            data = handle.read()
        audio = Audio(filename=os.path.basename(chunk_path), data=data, model=MESH_WHISPER_MODEL)
        text = ''
        done = None
        # Without a group the gateway always uses its first GPU node.
        group = getattr(self, 'placement_group', None) or uuid4().hex
        stream = self._client.transcribe_stream(
            StreamAudio(audio, language, vad_filter=bool(vad_filter), cache=False, options=options,
                        placement_group=group))
        events = (_stream_events(stream, check_cancel, cooperative=cooperative)
                  if check_cancel is not None else _collect_events(stream))
        try:
            for event in events:
                if isinstance(event, ProviderWait):
                    yield event
                    continue
                if done is not None:
                    raise RuntimeError("Unexpected event after transcription completed")
                kind = event.get("type")
                if kind == "transcript.text.delta":
                    text += str(event.get('delta') or '')
                    if options.get('word_timestamps'):
                        words = event.get('words')
                        if not isinstance(words, list) or bool(str(event.get('delta') or '').strip()) != bool(words):
                            raise RuntimeError('Missing word timestamps')
                        for word in words:
                            if not isinstance(word, dict) or not isinstance(word.get('word'), str) or not word['word'].strip():
                                raise RuntimeError('Invalid word timestamps')
                            start, end = word.get('start'), word.get('end')
                            if (isinstance(start, bool) or isinstance(end, bool) or
                                not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or
                                not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start):
                                raise RuntimeError('Invalid word timestamps')
                elif kind == "transcript.text.done":
                    done = event
                else:
                    raise RuntimeError("Unexpected transcription response")
                yield event
        finally:
            close = getattr(events, 'close', None)
            if close is not None:
                close()
        served = (done or {}).get("served_model")
        if served != MESH_WHISPER_MODEL:
            if not served or done.get("requested_model") != MESH_WHISPER_MODEL:
                raise RuntimeError("Incomplete transcription or wrong model")
            self.standby_model = served
        if text != str(done.get("text") or ""):
            raise RuntimeError("Incomplete transcription or wrong model")

    def transcribe_steps(self, audio_path: str, *, language: str | None = None,
                         vad_filter: bool = False, vad_parameters: dict | None = None,
                         word_timestamps: bool = False, mesh_stream: bool = False,
                         cancel_check=None, provider_slot=None, **options: Any):
        """Yield segments, cooperative waits, and one boundary per completed WAV."""
        from gigaam_backend import SAMPLE_RATE, GigaAMChunkPlan

        if word_timestamps:
            options['word_timestamps'] = True
        if vad_parameters is not None:
            options['vad_parameters'] = vad_parameters
        if (mesh_stream or provider_slot is not None) and cancel_check is None:
            cancel_check = lambda: None
        info = SimpleNamespace(language=language or 'unknown', language_probability=1.0 if language else 0.0)

        def items():
            plan = GigaAMChunkPlan(audio_path, vad_filter=vad_filter, vad_parameters=vad_parameters,
                                   cancel_check=cancel_check)
            found_speech = False
            try:
                for index, (chunk_start, _) in enumerate(plan.chunks):
                    if cancel_check is not None:
                        cancel_check()
                    offset = chunk_start / SAMPLE_RATE
                    chunk_has_speech = False
                    # One active Whisper WAV per web worker; GigaAM has its own provider scope.
                    yield from _wait_for_slot(provider_slot, cancel_check)
                    try:
                        events = self._chunk_events(plan.write_chunk(index), language, vad_filter, options,
                                                    cancel_check, cooperative=provider_slot is not None)
                        with closing(events):
                            for event in events:
                                if isinstance(event, ProviderWait):
                                    yield event
                                    continue
                                if event['type'] == 'transcript.text.done':
                                    if chunk_has_speech and not found_speech:
                                        detected = event.get('language')
                                        if not language and isinstance(detected, str) and detected.strip():
                                            info.language = detected.strip()
                                            info.language_probability = event.get('language_probability') or 0.0
                                        found_speech = True
                                    continue
                                text = str(event.get('delta') or '').strip()
                                if text:
                                    chunk_has_speech = True
                                    words = tuple(ParakeetWord(start=offset + w['start'], end=offset + w['end'], word=w['word'])
                                                  for w in (event['words'] if word_timestamps else ()))
                                    yield ParakeetSegment(start=offset + float(event.get('start') or 0.0),
                                                          end=offset + float(event.get('end') or 0.0),
                                                          text=text, words=words)
                    finally:
                        if provider_slot is not None:
                            provider_slot.release()
                    # No further submission occurs until the worker resumes us.
                    yield CHUNK_COMPLETE
            finally:
                plan.close()

        return items(), info

    def transcribe(self, audio_path: str, *, mesh_stream: bool = False,
                   **options: Any) -> tuple[Iterable[ParakeetSegment], ParakeetInfo | SimpleNamespace]:
        """Keep the ordinary transcribe contract for callers that don't schedule steps."""
        items, info = self.transcribe_steps(audio_path, mesh_stream=mesh_stream, **options)
        first = []
        if not mesh_stream:
            try:
                # The synchronous contract knows the language before returning.
                for item in items:
                    if item is not CHUNK_COMPLETE:
                        first.append(item)
                    elif first:
                        break
            except BaseException:
                items.close()
                raise
            info = ParakeetInfo(info.language, info.language_probability)

        def segments():
            with closing(items):
                yield from first
                for item in items:
                    if item is not CHUNK_COMPLETE:
                        yield item

        return segments(), info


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
