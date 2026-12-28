"""Loopback HTTP gateway backend for GigaAM-v3 and on-demand large-v3.

Serves only on 127.0.0.1 behind an authenticated reverse proxy; this provider
performs no authentication itself and must never be exposed directly.

Run without the web .env:

    python -m uvicorn gigaam_provider:app --host 127.0.0.1 --port 17654

The GPU is mandatory: weights are only ever loaded through a cudabroker lease
(the same reservation as the main whisper service, under a distinct
client_id). One request decodes at a time; startup does not acquire a model.
The lease is kept until another model needs the card; each request re-asserts it, so a
broker-side eviction recovers transparently. MESHCOMPUTE_MODELS names the model
settings file (see cudabroker docs/model-settings.md): what stays in RAM and
which CPU model answers while a GPU model loads. No VAD, no rechunking, no
retries: the prepared mono 16 kHz s16le WAV (<= 20 s, <= 1 MiB) is decoded in
one call, exactly like one GigaAM chunk.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import os
import re
import stat
import tempfile
import time
import wave
from contextlib import asynccontextmanager, contextmanager, ExitStack
from dataclasses import dataclass
from threading import Event, Lock
from typing import Literal
import httpx

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from model_registry import MODEL_PRIORITY
from prepared_models import cpu_prepared_managed_model, prepare_whisper
from runtime_support import LazyImport

torch = LazyImport("torch")
GigaAMModel = LazyImport("gigaam_backend", "GigaAMModel")
try:
    from cudabroker_client import CancellableAcquisition, ManagedModel
    from cudabroker_client.managed import AcquisitionError
    from cudabroker_client.pool import ModelPool, ResidentModel
    from cudabroker_client.settings import load_model_settings
except Exception:
    ManagedModel = None  # type: ignore[assignment]
    ModelPool = None
    CancellableAcquisition = None
    AcquisitionError = RuntimeError

logger = logging.getLogger("gigaam_provider")
inference_logger = logging.getLogger("uvicorn.error.inference")
inference_logger.setLevel(logging.INFO)

MODEL_NAME = "gigaam-v3"
WHISPER = 'large-v3'
COMMUNITY = 'whisper-community-1'
SAMPLE_RATE = 16000
MAX_SECONDS = 20.0
MAX_HOLD_SECONDS = 900  # a caller that died must not keep the card for longer
MAX_UPLOAD_BYTES = 1024 * 1024
MAX_BASE64_BYTES = 4 * ((MAX_UPLOAD_BYTES + 2) // 3)
MAX_MESH_JSON_BYTES = MAX_BASE64_BYTES + 4096

# Service env names (reported to the integrator):
CLIENT_ID = os.getenv("GIGAAM_PROVIDER_CLIENT_ID", "gigaam-provider")
BROKER_MODEL_ID = os.getenv("GIGAAM_PROVIDER_BROKER_MODEL_ID", "whisper-gigaam-v3")
VRAM_MB = int(os.getenv("GIGAAM_PROVIDER_VRAM_MB", "2000"))


def _mesh_worker_enabled():
    return os.getenv("WHISPER_MESH_GIGAAM_WORKER") == "1"


def _keep_in_ram(name, to_ram, to_gpu):
    """Options that park a model's weights in RAM, if its settings ask for it."""
    setting = state.pool.setting(name)
    options = {"to_ram": to_ram, "to_gpu": to_gpu} if setting.keep_in_ram else {}
    return {**options, "pinned": True} if setting.unload == "never" else options


def _first_run(whisper):
    """The first run reads libraries from disk and is slow: it belongs to the load."""
    import numpy
    whisper.detect_language(numpy.zeros(SAMPLE_RATE, dtype="float32"))
    return whisper


def _create_cpu_entry(name):
    """A CPU copy of a model: "gigaam-v3-cpu", or "<faster-whisper model>-cpu"."""
    model, threads = name.removesuffix("-cpu"), state.pool.setting(name).threads

    def load():
        if model == MODEL_NAME:
            if threads:
                torch.set_num_threads(threads)
            loaded = GigaAMModel.from_pretrained("cpu")
            with tempfile.NamedTemporaryFile(suffix=".wav") as silence:
                with wave.open(silence, "wb") as audio:
                    audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                    audio.writeframes(bytes(2 * SAMPLE_RATE))
                silence.flush()
                loaded._model.transcribe(silence.name)  # the first run is slow: not on a request
            return loaded
        from faster_whisper import WhisperModel
        return _first_run(WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads))
    return ResidentModel(load)


def _create_entry():
    """Same gigaam-v3 reservation as main, under a distinct broker client_id."""
    if ManagedModel is None:
        raise RuntimeError(
            "cudabroker_client is required for GPU model gigaam-v3; "
            "refusing an unmanaged GPU load"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the gigaam-v3 provider")
    return cpu_prepared_managed_model(
        ManagedModel,
        prepare=lambda: GigaAMModel.from_pretrained("cpu"),
        promote=lambda prepared: prepared.to_device("cuda"),
        discard=lambda prepared: prepared.unload(),
        model_id=BROKER_MODEL_ID,
        vram_mb=VRAM_MB,
        gpu_priority=MODEL_PRIORITY.get(MODEL_NAME, 0),
        cpu_capable=not _mesh_worker_enabled(),
        cpu_fallback=None if _mesh_worker_enabled() else lambda: GigaAMModel.from_pretrained("cpu"),
        client_id=CLIENT_ID,
        **_keep_in_ram(MODEL_NAME, lambda model: model.to_device("cpu"), lambda model: model.to_device("cuda")),
    )


def _create_whisper_entry():
    from faster_whisper import WhisperModel

    return cpu_prepared_managed_model(
        ManagedModel, prepare=lambda: prepare_whisper(WHISPER),
        promote=lambda path: _first_run(WhisperModel(path, device='cuda', compute_type='float16')),
        discard=lambda path: None, model_id='mesh-whisper-large-v3',
        client_id=CLIENT_ID, vram_mb=5200, gpu_priority=MODEL_PRIORITY[WHISPER],
        cpu_capable=False,
        **_keep_in_ram(WHISPER, lambda model: model.model.unload_model(to_cpu=True),
                       lambda model: model.model.load_model()),
    )


class _ProviderState:
    def __init__(self):
        self.entry = None
        self.whisper = None
        self.ready = False
        self.pool = ModelPool({}) if ModelPool else None


state = _ProviderState()


def _entry(model):
    if model == WHISPER and state.whisper is None:
        state.whisper = _create_whisper_entry()
        state.pool.add(WHISPER, state.whisper)
    return state.whisper if model == WHISPER else state.entry
_request_lock = Lock()
_whisper_lock = Lock()  # a slow load of one model must not stop the other
_community_lock = Lock()
_unresolved_acquisitions = []
_blocked_identities = set()
_unresolved_lock = Lock()
_reconcile_lock = Lock()
RECONCILE_ATTEMPTS = 5
RECONCILE_TOTAL_SECONDS = 30.0
RECONCILE_CALL_SECONDS = 2.0
RECONCILE_BACKOFF_SECONDS = 1.0
RECONCILE_IDLE_SECONDS = 30.0
RECONCILE_MAX_UNRESOLVED = 16
_IDENTITY_KEYS = ('model_id', 'client_id', 'worker_id', 'request_id')

@dataclass
class _Unresolved:
    acquisition: object
    identity: dict
    lease: object

def _identity(acquisition):
    return {key: acquisition.payload[key] for key in _IDENTITY_KEYS}

def _identity_key(identity):
    return tuple(identity[key] for key in _IDENTITY_KEYS)

def _retain_unresolved(acquisition, lease):
    identity = _identity(acquisition)
    with _unresolved_lock:
        _blocked_identities.add(_identity_key(identity))
        for item in _unresolved_acquisitions:
            if item.identity == identity:
                if lease is not None:
                    item.lease = lease
                return
        if len(_unresolved_acquisitions) >= RECONCILE_MAX_UNRESOLVED:
            dropped = _unresolved_acquisitions.pop(0)
            logger.error('Unresolved lease retention cap exceeded; dropped identity %s', dropped.identity)
        _unresolved_acquisitions.append(_Unresolved(acquisition, identity, lease))

async def _broker_request(acquisition, method, path, payload, timeout):
    url = acquisition.transport.config.url.rstrip('/') + path
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.request(method, url, json=payload)
        response.raise_for_status()
        return response.json()

async def _reconcile_one(item):
    deadline = time.monotonic() + RECONCILE_TOTAL_SECONDS
    async def call(method, path, payload=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError()
        timeout = min(RECONCILE_CALL_SECONDS, remaining)
        return await asyncio.wait_for(_broker_request(item.acquisition, method, path, payload, timeout), timeout)
    async def absent():
        status = await call('GET', '/v1/status')
        lease_id = getattr(item.lease, 'lease_id', None)
        return all(not (lease_id is not None and row.get('lease_id') == lease_id)
                   and not all(row.get(k) == v for k, v in item.identity.items())
                   for group in ('active_leases', 'queue') for row in status[group])
    for attempt in range(RECONCILE_ATTEMPTS):
        lease_id = getattr(item.lease, 'lease_id', None)
        if lease_id is not None:
            try:
                await call('POST', '/v1/release', {'lease_id': lease_id})
            except Exception:
                pass
        try:
            response = await call('POST', '/v1/cancel', item.identity)
            if response.get('status') in ('cancelled', 'not_found') and await absent():
                return True
        except Exception:
            pass
        remaining = deadline - time.monotonic()
        if attempt + 1 < RECONCILE_ATTEMPTS and remaining > 0:
            await asyncio.sleep(min(RECONCILE_BACKOFF_SECONDS * (attempt + 1), remaining))
    try:
        return await absent()
    except Exception:
        return False

async def _reconcile_pending():
    if not _reconcile_lock.acquire(blocking=False):
        return
    try:
        with _unresolved_lock:
            pending = list(_unresolved_acquisitions)
        for item in pending:
            if await _reconcile_one(item):
                with _unresolved_lock:
                    if item in _unresolved_acquisitions:
                        _unresolved_acquisitions.remove(item)
                logger.info('Reconciled broker request %s', item.identity)
    finally:
        _reconcile_lock.release()

async def _idle_housekeeping():
    while True:
        await asyncio.sleep(RECONCILE_IDLE_SECONDS)
        if not any(lock.locked() for lock in (_request_lock, _whisper_lock, _community_lock)):
            await _reconcile_pending()


class RequestCancelled(Exception):
    pass


class _TrackedAcquisition:
    def __init__(self, acquisition):
        self.acquisition = acquisition
        self.outcome = None

    def acquire(self):
        self.outcome = self.acquisition.acquire()
        return self.outcome

    def __getattr__(self, name):
        return getattr(self.acquisition, name)


def _retain_if_release_unknown(acquisition, lease):
    if lease is not None and not acquisition._release_confirmed(lease):
        _retain_unresolved(acquisition, lease)


def _deadline_seconds(headers):
    value = headers.get('x-mesh-deadline-unix-ms')
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError('invalid deadline')
    try:
        return int(value) / 1000
    except OverflowError:
        raise ValueError('invalid deadline') from None


async def _watch_request(request, deadline, cancelled, acquisition):
    while True:
        if cancelled.is_set() or (deadline is not None and time.time() >= deadline) or await request.is_disconnected():
            cancelled.set()
            outcome = await asyncio.to_thread(acquisition.cancel)
            if outcome is not None and outcome.status == 'unknown':
                _retain_unresolved(acquisition, outcome.lease)
            return
        await asyncio.sleep(0.05)


async def _run_request(request, deadline, acquisition, function, *args):
    cancelled = Event()
    watcher = asyncio.create_task(_watch_request(request, deadline, cancelled, acquisition))
    worker = asyncio.create_task(run_in_threadpool(function, *args, cancelled, acquisition))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancelled.set()
        await asyncio.shield(asyncio.to_thread(acquisition.cancel))
        await asyncio.shield(worker)
        raise
    finally:
        if cancelled.is_set():
            await asyncio.shield(watcher)
        else:
            watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await _reconcile_pending()


def _acquire_for_request(entry, cancelled, acquisition, *, native=False):
    if cancelled.is_set():
        raise RequestCancelled()
    if hasattr(acquisition, 'payload'):
        with _unresolved_lock:
            if _identity_key(_identity(acquisition)) in _blocked_identities:
                raise RequestCancelled()
    def check_cancelled():
        if cancelled.is_set():
            raise RequestCancelled()
    try:
        if native:
            entry.acquire(cancellation=cancelled, acquisition=acquisition)
        else:
            entry.acquire(cancellation=cancelled, acquisition=acquisition, cancel_check=check_cancelled)
    except RequestCancelled:
        outcome = getattr(acquisition, 'outcome', None)
        _retain_if_release_unknown(acquisition, outcome.lease if outcome else None)
        raise
    except AcquisitionError as exc:
        if exc.outcome.status == 'unknown':
            _retain_unresolved(acquisition, exc.outcome.lease)
        if cancelled.is_set():
            raise RequestCancelled() from exc
        raise
    except RuntimeError as exc:
        if not cancelled.is_set():
            raise
        outcome = getattr(acquisition, 'outcome', None)
        _retain_if_release_unknown(acquisition, outcome.lease if outcome else None)
        raise RequestCancelled() from exc
    if cancelled.is_set():
        lease = getattr(entry, 'lease', None)
        try:
            entry.release()
        finally:
            _retain_if_release_unknown(acquisition, lease)
        raise RequestCancelled()


def _validate_wav(data: bytes) -> int:
    """Accept only prepared mono s16le 16 kHz PCM WAV; return the frame count."""
    try:
        handle = wave.open(io.BytesIO(data), "rb")
    except (wave.Error, EOFError) as exc:
        raise HTTPException(status_code=400, detail=f"file must be a PCM WAV: {exc}") from exc
    with handle:
        channels, width, rate, frames = (
            handle.getnchannels(),
            handle.getsampwidth(),
            handle.getframerate(),
            handle.getnframes(),
        )
        if channels != 1:
            raise HTTPException(status_code=400, detail="file must be mono")
        if width != 2:
            raise HTTPException(status_code=400, detail="file must be signed 16-bit PCM")
        if rate != SAMPLE_RATE:
            raise HTTPException(status_code=400, detail=f"file must be {SAMPLE_RATE} Hz")
        if frames <= 0:
            raise HTTPException(status_code=400, detail="file contains no audio")
        if frames > MAX_SECONDS * SAMPLE_RATE:
            raise HTTPException(status_code=400, detail=f"audio exceeds {MAX_SECONDS:g} s")
        pcm = handle.readframes(frames)
    if len(pcm) != frames * 2:
        raise HTTPException(status_code=400, detail="truncated WAV data")
    return frames


def _decode_wav(wav_bytes: bytes, cancelled=None, acquisition=None) -> str:
    """One prepared WAV in, one decode out; requests are serialized."""
    started = time.perf_counter()
    name = state.pool.pick(MODEL_NAME, lambda standby: standby == f"{MODEL_NAME}-cpu")
    if name != MODEL_NAME:
        return _standby_text(name, wav_bytes)
    with _request_lock:
        entry = state.entry
        # Idempotent while a request lease is held; re-promotes after a
        # broker-side eviction of an idle lease.
        if cancelled is None:
            entry.acquire()
        else:
            _acquire_for_request(entry, cancelled, acquisition)
        with entry.inference() as model:
            if cancelled is not None and cancelled.is_set():
                raise RequestCancelled()
            entry.touch(active=True)
            with tempfile.TemporaryDirectory(prefix="gigaam-provider-") as directory:
                path = os.path.join(directory, "request.wav")
                with open(path, "wb") as handle:
                    handle.write(wav_bytes)
                text = str(model._model.transcribe(path) or "").strip()
                if cancelled is not None and cancelled.is_set():
                    raise RequestCancelled()
    logger.info("decoded %d bytes in %.0f ms", len(wav_bytes), (time.perf_counter() - started) * 1000)
    return text


def _warm_model(model, seconds):
    """Load the model, run it once on silence and hold it on the GPU."""
    started = time.monotonic()
    try:
        entry = _entry(model)
        with _whisper_lock if model == WHISPER else _request_lock:
            entry.acquire()
            _hold_model(model, seconds)
        # The first run after a load is slow, so spend it here.
        if model == WHISPER:
            _whisper_events(_silence_wav(), "ru", {"beam_size": 1, "vad_filter": False})
        else:
            _decode_wav(_silence_wav())
    except RuntimeError as exc:
        logger.warning("cannot warm %s: %s", model, exc)
        raise HTTPException(status_code=503, detail=f"cannot load {model}") from exc
    took = round(time.monotonic() - started, 2)
    logger.info("warmed %s in %.2f s", model, took)
    return {"device": entry.current_device, "took_seconds": took}


def _hold_model(model, seconds):
    entry = _entry(model)
    if entry.current_device != "cuda":
        return None  # GigaAM can fall back to the CPU, where nothing pushes it out
    try:
        return entry.hold(seconds)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"{model} was unloaded") from exc


def _silence_wav(seconds=0.5):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"\x00\x00" * int(seconds * SAMPLE_RATE))
    return buffer.getvalue()


@contextmanager
def _inference_log(model, device):
    uuid = None
    if device == 'cuda':
        try:
            uuid = str(torch.cuda.get_device_properties(0).uuid)
        except Exception:
            uuid = os.getenv('WHISPER_GPU_UUID')
    start = time.time_ns()
    try:
        yield
    finally:
        inference_logger.info(json.dumps(dict(event='inference', model=model, device=device,
                                              gpu_uuid=uuid, start_ns=start, end_ns=time.time_ns())))


def _serves(data, language, options):
    """Which standby can take this request: GigaAM knows only Russian and no word times."""
    spoken = []

    def serves(standby):
        if options.get('word_timestamps'):
            return False
        if not standby.startswith(MODEL_NAME):
            return True
        if not spoken and (found := language or _detect_language(data)):
            spoken.append(found)
        return spoken == ['ru']
    return serves


def _detect_language(data):
    from faster_whisper.audio import decode_audio
    for name in state.pool.setting(WHISPER).standby:
        if not name.startswith(MODEL_NAME) and state.pool.entries[name].ready:
            with state.pool.entries[name].inference() as model:
                return model.detect_language(decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE))[0]
    return None


def _standby_text(name, data):
    with state.pool.entries[name].inference() as model, tempfile.TemporaryDirectory(prefix="gigaam-provider-") as directory:
        path = os.path.join(directory, "request.wav")
        with open(path, "wb") as handle:
            handle.write(data)
        with _inference_log(name, 'cpu'):
            return str(model._model.transcribe(path) or "").strip()


def _standby_events(name, data, language, options, emit):
    """The same events as large-v3 gives; the last one names the model that answered."""
    if name.startswith(MODEL_NAME):
        text, language, probability = _standby_text(name, data), 'ru', 1.0
        parts = [(text, 0.0, _validate_wav(data) / SAMPLE_RATE)] if text else []
    else:
        with state.pool.entries[name].inference() as model, _inference_log(name, 'cpu'):
            segments, info = model.transcribe(io.BytesIO(data), language=language, **{**options, 'beam_size': 1})
            parts = [(segment.text, segment.start, segment.end) for segment in segments]
        language, probability = info.language, info.language_probability
    events = [dict(type='transcript.text.delta', delta=text, segment_id=str(i), start=start, end=end)
              for i, (text, start, end) in enumerate(parts)]
    events.append(dict(type='transcript.text.done', served_model=name, requested_model=WHISPER,
                       text=''.join(part[0] for part in parts), language=language, language_probability=probability))
    if emit is None:
        return events
    for event in events:
        emit(event)


def _whisper_events(data, language, options, cancelled=None, acquisition=None, emit=None):
    entry = _entry(WHISPER)
    name = state.pool.pick(WHISPER, _serves(data, language, options),
                           cancelled.is_set if cancelled is not None else lambda: False)
    if name != WHISPER:
        return _standby_events(name, data, language, options, emit)
    with _whisper_lock:
        if cancelled is None:
            entry.acquire()
        else:
            _acquire_for_request(entry, cancelled, acquisition)
        with entry.inference() as model:
            if cancelled is not None and cancelled.is_set():
                raise RequestCancelled()
            entry.touch(active=True)
            segments = None
            events = []
            text = []
            try:
                with _inference_log(WHISPER, 'cuda'):
                    segments, info = model.transcribe(io.BytesIO(data), language=language, **options)
                    for i, seg in enumerate(segments):
                        if cancelled is not None and cancelled.is_set():
                            raise RequestCancelled()
                        event = dict(type='transcript.text.delta', delta=seg.text, segment_id=str(i),
                                     start=seg.start, end=seg.end)
                        if options.get('word_timestamps'):
                            event['words'] = [dict(start=w.start, end=w.end, word=w.word)
                                              for w in (seg.words or [])]
                        text.append(seg.text)
                        if emit is not None:
                            emit(event)
                        else:
                            events.append(event)
                event = dict(type='transcript.text.done', served_model=WHISPER,
                             text=''.join(text),
                             language=info.language, language_probability=info.language_probability)
                if emit is not None:
                    emit(event)
                else:
                    events.append(event)
            finally:
                if segments is not None and hasattr(segments, 'close'):
                    segments.close()
                entry.touch(active=False)
    logger.info('decoded %s: %d bytes', WHISPER, len(data))
    return events


def _diarization_events(fd, cancelled, acquisition, emit):
    import numpy as np
    from diarization_backend import Community1Model

    def check():
        if cancelled.is_set():
            raise RequestCancelled()

    def hook(step, *args, **kwargs):
        check()
        total, completed = kwargs.get('total'), kwargs.get('completed')
        if type(total) is int and type(completed) is int and 0 <= completed <= total:
            emit(dict(type='diarization.progress', step=str(step), total=total, completed=completed))

    lock = _community_lock if os.getenv('WHISPER_MESH_PARALLEL') == '1' else _request_lock
    with (os.fdopen(fd, 'rb') if isinstance(fd, int) else fd) as source, lock:
            check()
            samples = np.memmap(source, dtype='<f4', mode='c')
            model = Community1Model.from_pretrained('cpu')
            entry = None
            scope = ExitStack()
            try:
                check()
                device = os.getenv('WHISPER_DIARIZATION_DEVICE', 'cuda').strip().lower()
                use_cuda = device != 'cpu' and torch.cuda.is_available()
                if use_cuda and device == 'auto':
                    try:
                        free, _ = torch.cuda.mem_get_info()
                        use_cuda = free >= (1536 + int(os.getenv('WHISPER_VRAM_HEADROOM_MB', '768'))) * 1024 ** 2
                    except Exception:
                        pass
                if use_cuda:
                    if ManagedModel is None:
                        raise RuntimeError('Community-1 GPU requires cudabroker_client')
                    def promote():
                        check()
                        return model.to_device('cuda')
                    entry = ManagedModel(model_id='mesh-whisper-community-1', loader=promote,
                                         vram_mb=1536, gpu_priority=MODEL_PRIORITY.get(MODEL_NAME, 10) + 1,
                                         cpu_capable=False, client_id=CLIENT_ID)
                    _acquire_for_request(entry, cancelled, acquisition, native=True)
                    model = scope.enter_context(entry.inference())
                    check()
                    with _inference_log(COMMUNITY, 'cuda'):
                        turns = model.diarize(samples, hook=hook)
                    check()
                    device = model.device
                else:
                    with _inference_log(COMMUNITY, 'cpu'):
                        turns = model.diarize(samples, hook=hook)
                    check()
                    device = 'cpu'
            finally:
                try:
                    if model is not None:
                        model.unload()
                finally:
                    try:
                        scope.close()
                    finally:
                        if entry is not None:
                            lease = getattr(entry, 'lease', None)
                            try:
                                entry.release()
                            finally:
                                _retain_if_release_unknown(acquisition, lease)
            emit(dict(type='transcript.text.done', served_model=COMMUNITY, turns=turns, device=device))


async def _stream_whisper(data, language, options, deadline, acquisition, function=None):
    cancelled = Event()
    proceed = Event()
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event):
        loop.call_soon_threadsafe(queue.put_nowait, event)
        while not proceed.wait(0.05):
            if cancelled.is_set():
                raise RequestCancelled()
        proceed.clear()
        if cancelled.is_set():
            raise RequestCancelled()

    def run():
        try:
            if function is None:
                _whisper_events(data, language, options, cancelled, acquisition, emit)
            else:
                function(data, cancelled, acquisition, emit)
        except RequestCancelled:
            pass
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    worker = asyncio.create_task(asyncio.to_thread(run))
    async def watch_deadline():
        if deadline is not None:
            await asyncio.sleep(max(0, deadline - time.time()))
            cancelled.set()
            outcome = await asyncio.to_thread(acquisition.cancel)
            if outcome is not None and outcome.status == 'unknown':
                _retain_unresolved(acquisition, outcome.lease)
    watcher = asyncio.create_task(watch_deadline())
    complete = False
    try:
        while True:
            event = await queue.get()
            if event is None:
                complete = True
                break
            if isinstance(event, Exception):
                raise event
            yield f'data: {json.dumps(event)}\n\n'
            proceed.set()
    finally:
        if not complete:
            cancelled.set()
            proceed.set()
            outcome = await asyncio.shield(asyncio.to_thread(acquisition.cancel))
            if outcome is not None and outcome.status == 'unknown':
                _retain_unresolved(acquisition, outcome.lease)
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await asyncio.shield(worker)
        await _reconcile_pending()


class _ClosingStreamingResponse(StreamingResponse):
    def __init__(self, *args, resource=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.resource = resource

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                if self.resource is not None:
                    self.resource.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # The private job has one model and its own lifecycle. The shared provider
    # settings may preload unrelated GPU models or permit CPU substitution.
    state.pool = ModelPool({} if _mesh_worker_enabled() else load_model_settings())
    state.entry = None if os.getenv('WHISPER_STT_ONLY') == '1' else _create_entry()
    if state.entry is not None:
        state.pool.add(MODEL_NAME, state.entry)
    for name, setting in state.pool.settings.items():
        if setting.device == 'cpu':
            state.pool.add(name, _create_cpu_entry(name))
        elif name == WHISPER:
            _entry(WHISPER)
        elif name != MODEL_NAME:
            raise RuntimeError(f'{name}: this service has no such GPU model')
    state.ready = False
    try:
        state.ready = True
        state.pool.start()
        housekeeping = asyncio.create_task(_idle_housekeeping())
        logger.info("gigaam-v3 provider ready (client_id=%s, model_id=%s)", CLIENT_ID, BROKER_MODEL_ID)
        yield
    finally:
        state.ready = False
        if 'housekeeping' in locals():
            housekeeping.cancel()
            await asyncio.gather(housekeeping, return_exceptions=True)
        if state.whisper is not None:
            whisper, state.whisper = state.whisper, None
            try:
                whisper.release()
            except Exception:
                logger.exception('failed to release large-v3')
        entry, state.entry = state.entry, None
        if entry is not None:
            try:
                entry.release()
            except Exception:
                logger.exception("failed to release the broker lease on shutdown")


app = FastAPI(title="GigaAM-v3 provider", lifespan=lifespan)


@app.get("/health")
async def health():
    with _unresolved_lock:
        unresolved = len(_unresolved_acquisitions)
    loaded = [name for name, entry in state.pool.entries.items() if getattr(entry, "ready", False)]
    # For the gateway: how long a request may wait for the card before it comes
    # here without one, because a loaded CPU model can answer it.
    standby_ms = {name: setting.standby_after_ms for name, setting in state.pool.settings.items()
                  if set(setting.standby) & set(loaded)}
    return {"status": "ok", "model": MODEL_NAME, "ready": state.ready, "loaded": loaded, "standby_ms": standby_ms,
            "unresolved_leases": unresolved}


class WarmRequest(BaseModel):
    models: list[Literal["gigaam-v3", "large-v3"]] = Field(default=[MODEL_NAME, WHISPER], min_length=1)
    hold_seconds: float = Field(default=120, ge=1, le=MAX_HOLD_SECONDS)


@app.post("/v1/warm")
def warm(body: WarmRequest):
    """Load models before they are needed and keep them for hold_seconds.

    Until the hold ends no other model can push them off the card; after it one
    can, when it needs the room. Repeat the call to extend the hold. A caller that
    does not want to wait may close the connection: loading goes on.
    """
    if _mesh_worker_enabled():
        raise HTTPException(status_code=404, detail="not found")
    if MODEL_NAME in body.models and state.entry is None:
        raise HTTPException(status_code=503, detail="gigaam-v3 unavailable on this node")
    models = list(dict.fromkeys(body.models))
    result = {model: _warm_model(model, body.hold_seconds) for model in models}
    # Loading the next model took time: every hold starts from this answer.
    for model in models:
        result[model]["held_until"] = _hold_model(model, body.hold_seconds)
    return {"models": result}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    request: Request,
    model: str = Form(...),
    file: UploadFile = File(...),
    response_format: str = Form("json"),
    language: str | None = Form(None),
    stream: bool = Form(False),
    word_timestamps: bool = Form(False),
    vad_filter: bool = Form(True),
    vad_parameters: str | None = Form(None),
    beam_size: int = Form(5),
    temperature: float = Form(0.0),
    condition_on_previous_text: bool = Form(False),
    initial_prompt: str | None = Form(None),
    no_speech_threshold: float = Form(0.6),
    log_prob_threshold: float = Form(-1.0),
    compression_ratio_threshold: float = Form(2.4),
):
    if _mesh_worker_enabled():
        raise HTTPException(status_code=404, detail="not found")
    if model not in (MODEL_NAME, WHISPER, COMMUNITY) or stream != (model in (WHISPER, COMMUNITY)):
        raise HTTPException(status_code=400, detail='expected gigaam-v3 or streaming large-v3')
    if model == MODEL_NAME and os.getenv('WHISPER_STT_ONLY') == '1':
        raise HTTPException(status_code=503, detail='gigaam-v3 unavailable on this node')
    if response_format != "json":
        raise HTTPException(status_code=400, detail="only response_format=json is served")
    inline = model == COMMUNITY and os.getenv('WHISPER_MESH_PARALLEL') == '1' and file.filename == 'samples.f32'
    limit = 16 * 1024 * 1024 if inline else MAX_UPLOAD_BYTES
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail='file exceeds upload limit')
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if inline:
        if len(data) % 4:
            raise HTTPException(status_code=400, detail='invalid PCM file')
    elif model == COMMUNITY:
        spool = os.getenv('WHISPER_DIARIZATION_SPOOL')
        if not spool:
            raise HTTPException(status_code=503, detail='diarization spool disabled')
        if re.fullmatch(b'[0-9a-f]{32}', data) is None:
            raise HTTPException(status_code=400, detail='invalid spool identifier')
    else:
        _validate_wav(data)
    try:
        deadline = _deadline_seconds(request.headers)
    except ValueError:
        raise HTTPException(status_code=400, detail='invalid mesh deadline') from None
    if CancellableAcquisition is None:
        raise HTTPException(status_code=503, detail='cancellable broker client unavailable')
    whisper = model == WHISPER
    acquisition = _TrackedAcquisition(CancellableAcquisition(
        'mesh-whisper-community-1' if model == COMMUNITY else 'mesh-whisper-large-v3' if whisper else BROKER_MODEL_ID,
        vram_mb=1536 if model == COMMUNITY else 5200 if whisper else VRAM_MB,
        gpu_priority=MODEL_PRIORITY.get(MODEL_NAME, 10) + 1 if model == COMMUNITY else MODEL_PRIORITY[WHISPER] if whisper else MODEL_PRIORITY.get(MODEL_NAME, 0),
        cpu_capable=model != COMMUNITY and not whisper and not _mesh_worker_enabled(),
        client_id=CLIENT_ID,
    ))
    if model == WHISPER:
        try:
            vad_options = json.loads(vad_parameters) if vad_parameters is not None else None
            if vad_options is not None and not isinstance(vad_options, dict):
                raise ValueError('vad_parameters must be an object')
        except ValueError:
            raise HTTPException(status_code=400, detail='invalid vad_parameters') from None
        if vad_filter and vad_options is None:
            vad_options = {'threshold': 0.5, 'min_speech_duration_ms': 250,
                           'min_silence_duration_ms': 700, 'speech_pad_ms': 200}
        options = dict(beam_size=beam_size, temperature=temperature, word_timestamps=word_timestamps,
                       condition_on_previous_text=condition_on_previous_text, vad_filter=vad_filter, vad_parameters=vad_options,
                       no_speech_threshold=no_speech_threshold, log_prob_threshold=log_prob_threshold,
                       compression_ratio_threshold=compression_ratio_threshold)
        if initial_prompt is not None:
            options['initial_prompt'] = initial_prompt
        return _ClosingStreamingResponse(_stream_whisper(data, language, options, deadline, acquisition),
                                 media_type='text/event-stream')
    if model == COMMUNITY:
        if inline:
            source = tempfile.TemporaryFile()
            try:
                source.write(data)
                source.seek(0)
                return _ClosingStreamingResponse(_stream_whisper(source, None, None, deadline, acquisition, _diarization_events),
                                                 resource=source, media_type='text/event-stream')
            except BaseException:
                source.close()
                raise
        try:
            fd = os.open(os.path.join(spool, data.decode() + '.pcm'), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            info = os.fstat(fd)
            from diarization_backend import MAX_PCM_BYTES
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_PCM_BYTES or info.st_size % 4:
                os.close(fd)
                raise ValueError('invalid PCM file')
        except (OSError, ValueError):
            raise HTTPException(status_code=400, detail='invalid PCM file') from None
        source = os.fdopen(fd, 'rb')
        return _ClosingStreamingResponse(_stream_whisper(source, None, None, deadline, acquisition, _diarization_events),
                                         resource=source, media_type='text/event-stream')
    try:
        text = await _run_request(request, deadline, acquisition, _decode_wav, data)
    except RequestCancelled:
        raise HTTPException(status_code=408, detail='request cancelled') from None
    return {"text": text}


@app.post("/mesh/gigaam")
async def mesh_gigaam(request: Request):
    """Private job-runtime invocation; never expose the worker directly."""
    if not _mesh_worker_enabled():
        raise HTTPException(status_code=404, detail="not found")
    if os.getenv("WHISPER_STT_ONLY") == "1":
        raise HTTPException(status_code=503, detail="gigaam-v3 unavailable on this node")
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=400, detail="expected application/json")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_MESH_JSON_BYTES:
            raise HTTPException(status_code=413, detail="JSON input exceeds limit")
        body.extend(chunk)
    try:
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        payload = json.loads(body, object_pairs_hook=unique_pairs)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(status_code=400, detail="invalid JSON") from None
    if (not isinstance(payload, dict) or set(payload) != {"model", "audio_base64"}
            or payload["model"] != MODEL_NAME or not isinstance(payload["audio_base64"], str)):
        raise HTTPException(status_code=400, detail="expected gigaam-v3 and audio_base64")
    encoded = payload["audio_base64"]
    if len(encoded) > MAX_BASE64_BYTES:
        raise HTTPException(status_code=413, detail="audio exceeds upload limit")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="invalid audio_base64") from None
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="audio exceeds upload limit")
    _validate_wav(data)
    try:
        deadline = _deadline_seconds(request.headers)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid mesh deadline") from None
    if CancellableAcquisition is None:
        raise HTTPException(status_code=503, detail="cancellable broker client unavailable")
    acquisition = _TrackedAcquisition(CancellableAcquisition(
        BROKER_MODEL_ID, vram_mb=VRAM_MB,
        gpu_priority=MODEL_PRIORITY.get(MODEL_NAME, 0),
        cpu_capable=False, client_id=CLIENT_ID,
    ))
    try:
        text = await _run_request(request, deadline, acquisition, _decode_wav, data)
    except RequestCancelled:
        raise HTTPException(status_code=408, detail="request cancelled") from None
    return {"text": text}
