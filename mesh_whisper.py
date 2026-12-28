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
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable
from uuid import uuid4

from transcription_types import ParakeetInfo, ParakeetSegment, ParakeetWord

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

def _stream_events(stream, check_cancel):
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
                event, error = events.get(timeout=.05)
            except queue.Empty:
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


class RemoteWhisperModel:
    """WhisperModel contract (transcribe -> (segments, info)) over the mesh SSE API.

    Receives only small prepared 20s WAV chunks; the raw recording is never
    read here. The client rejects oversized input at the boundary.
    """

    # The web preview/chunk-plan paths stay on local models; the mesh serves
    # whole jobs through the standard transcribe contract only.
    supports_audio_chunks = False
    # The CPU model that answered a part of this job while large-v3 was loading.
    standby_model = None

    def __init__(self, client):
        self._client = client

    def _chunk_events(self, chunk_path: str, language: str | None, vad_filter: bool, options: dict, check_cancel=None):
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
        events = _stream_events(stream, check_cancel) if check_cancel is not None else _collect_events(stream)
        try:
            for event in events:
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
    def _decode_chunk_events(self, chunk_path, language, vad_filter, options, check_cancel=None):
        events = list(self._chunk_events(chunk_path, language, vad_filter, options, check_cancel))
        return [(str(e.get('delta') or ''), float(e.get('start') or 0.0), float(e.get('end') or 0.0), e.get('words', []))
                for e in events if e['type'] == 'transcript.text.delta'], events[-1]

    def transcribe(self, audio_path: str, *, language: str | None = None,
                   vad_filter: bool = False, vad_parameters: dict | None = None,
                   word_timestamps: bool = False, mesh_stream: bool = False,
                   cancel_check=None, **options: Any) -> tuple[Iterable[ParakeetSegment], ParakeetInfo]:
        if word_timestamps:
            options['word_timestamps'] = True
        if mesh_stream and cancel_check is None:
            cancel_check = lambda: None
        from gigaam_backend import SAMPLE_RATE, GigaAMChunkPlan
        def segment(text, start, end, words, offset):
            return ParakeetSegment(start=offset + start, end=offset + end, text=text.strip(),
                                   words=tuple(ParakeetWord(start=offset + w['start'], end=offset + w['end'], word=w['word']) for w in words))
        if vad_parameters is not None:
            options['vad_parameters'] = vad_parameters

        plan = GigaAMChunkPlan(audio_path, vad_filter=vad_filter, vad_parameters=vad_parameters)
        chunks = iter(enumerate(plan.chunks))
        if mesh_stream:
            info = SimpleNamespace(language=language or 'unknown', language_probability=1.0 if language else 0.0)
            def stream_segments():
                found_speech = False
                try:
                    for index, (chunk_start, chunk_end) in chunks:
                        cancel_check()
                        chunk_has_speech = False
                        events = self._chunk_events(plan.write_chunk(index), language, vad_filter, options, cancel_check)
                        try:
                            for event in events:
                                if event['type'] == 'transcript.text.delta':
                                    text = str(event.get('delta') or '').strip()
                                    if text:
                                        chunk_has_speech = True
                                        yield segment(text, float(event.get('start') or 0.0), float(event.get('end') or 0.0), event.get('words', []) if word_timestamps else [], chunk_start / SAMPLE_RATE)
                                elif chunk_has_speech and not found_speech:
                                    detected = event.get('language')
                                    detected = detected.strip() if isinstance(detected, str) else ''
                                    if not language and detected:
                                        info.language = detected
                                        info.language_probability = event.get('language_probability') or 0.0
                                    found_speech = True
                        finally:
                            events.close()
                finally:
                    plan.close()
            return stream_segments(), info
        first = None
        try:
            for index, (chunk_start, chunk_end) in chunks:
                deltas, metadata = self._decode_chunk_events(plan.write_chunk(index), language, vad_filter, options, cancel_check)
                if any(text.strip() for text, _, _, _ in deltas):
                    first = (chunk_start, deltas, metadata)
                    break
        except BaseException:
            plan.close()
            raise
        metadata = first[2] if first else {}
        detected = metadata.get("language")
        detected = detected.strip() if isinstance(detected, str) else ""
        info = ParakeetInfo(language=language or detected or "unknown",
                            language_probability=1.0 if language else (metadata.get("language_probability") or 0.0) if detected else 0.0)

        def decode_segments():
            try:
                if first:
                    chunk_start, deltas, _ = first
                    for text, start, end, words in deltas:
                        if text.strip():
                            yield segment(text, start, end, words if word_timestamps else [], chunk_start / SAMPLE_RATE)
                for index, (chunk_start, chunk_end) in chunks:
                    events = self._chunk_events(plan.write_chunk(index), language, vad_filter, options, cancel_check)
                    for event in events:
                        if event['type'] != 'transcript.text.delta':
                            continue
                        text = str(event.get('delta') or '')
                        start = float(event.get('start') or 0.0)
                        end = float(event.get('end') or 0.0)
                        if text.strip():
                            yield segment(text, start, end, event.get('words', []) if word_timestamps else [], chunk_start / SAMPLE_RATE)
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
