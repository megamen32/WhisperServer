"""Exercise the real web worker and both mesh adapters with an in-process provider."""
import queue
import threading
import time
from types import SimpleNamespace

import pytest

import main
from tests.test_mesh_whisper import done_event, mesh_env, stub_compute_client
from tests.test_worker_chunks import request, worker_runtime


@pytest.mark.parametrize('stream,parallel', [(False, False), (True, False), (True, True)])
def test_waiting_gigaam_finishes_before_the_next_large_v3_provider_call(
        worker_runtime, monkeypatch, stub_compute_client, mesh_env, stream, parallel):
    work = queue.Queue()
    work.put(dict(request('long', 45, 6000), model=main.OPENAI_WHISPER_INTERNAL_MODEL,
                  requested_model='whisper-1', stream=stream, vad_filter=False, diarize=parallel))
    trace = []
    active_whisper = threading.Event()
    ready_short = threading.Event()
    short_computed = threading.Event()
    if parallel:
        monkeypatch.setenv('WHISPER_MESH_PARALLEL', '1')
        monkeypatch.setenv('WHISPER_DIARIZATION_SPOOL', str(worker_runtime))

        def diarize(*_args, **_kwargs):
            # Keep the existing ASR producer active across the first handoff.
            assert short_computed.wait(3)
            return [{'start': 0, 'end': 45, 'speaker': 'SPEAKER_00'}]

        monkeypatch.setattr(main, 'diarize_audio', diarize)

    class Client:
        def __init__(self, _options):
            pass

        async def transcribe_stream(self, audio):
            assert audio.audio.model == 'large-v3'
            index = trace.count('large-v3')
            trace.append('large-v3')
            active_whisper.set()
            try:
                if index == 0:
                    # Arrive during inference, not before the long job is scheduled.
                    # This provider chunk contains silence and produces no segments.
                    work.put(request('short', 1, 2000))
                    ready_short.set()
                    yield done_event('')
                else:
                    yield {'type': 'transcript.text.delta', 'delta': 'long', 'start': 0, 'end': 1,
                           'words': [{'start': 0, 'end': 1, 'word': 'long'}]}
                    yield done_event('long', language='ru', language_probability=1.0)
            finally:
                active_whisper.clear()

        async def transcribe(self, audio):
            assert audio.model == 'gigaam-v3'
            assert ready_short.is_set()
            assert not active_whisper.is_set(), 'handoff must wait for the provider call to close'
            trace.append('gigaam-v3')
            short_computed.set()
            return 'short'

    class Responses(queue.Queue):
        def put(self, event):
            super().put(event)
            if event.get('final'):
                trace.append(f'{event["request_id"]} done')

    monkeypatch.setattr(stub_compute_client, 'HTTPClient', Client)
    monkeypatch.setattr(main, 'OPENAI_DEFAULT_MODEL', 'large-v3')
    monkeypatch.setattr(main, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    responses = Responses()
    deadline = time.monotonic() + 3
    stop = SimpleNamespace(is_set=lambda: sum(e.endswith(' done') for e in trace) >= 2
                           or time.monotonic() > deadline)
    main.model_worker(work, responses, stop, {})
    events = list(responses.queue)
    assert trace == ['large-v3', 'gigaam-v3', 'short done', 'large-v3', 'large-v3', 'long done']
    finals = {event['request_id']: event['result'] for event in events if 'result' in event}
    assert finals['short']['served_model'] == 'gigaam-v3'
    assert finals['long']['served_model'] == 'large-v3'
    assert finals['long']['language'] == 'ru'
    assert [(s['start'], s['end'], s['text']) for s in finals['long']['segments']] == [
        (20, 21, 'long'), (40, 41, 'long')]
