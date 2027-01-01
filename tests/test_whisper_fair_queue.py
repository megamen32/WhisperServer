"""Exercise the real web worker and both mesh adapters with an in-process provider."""
import asyncio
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
            # Keep diarization active across the first handoff.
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
                    # This provider chunk contains silence and produces no segments.
                    yield done_event('')
                else:
                    yield {'type': 'transcript.text.delta', 'delta': 'long', 'start': 0, 'end': 1,
                           'words': [{'start': 0, 'end': 1, 'word': 'long'}]}
                    yield done_event('long', language='ru', language_probability=1.0)
            finally:
                active_whisper.clear()
                if index == 0:
                    work.put(request('short', 1, 2000))
                    ready_short.set()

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


def test_short_phrases_answer_while_large_v3_wav_is_in_flight(
        worker_runtime, monkeypatch, stub_compute_client, mesh_env):
    work = queue.Queue()
    work.put(dict(request('long', 45, 6000), model=main.OPENAI_WHISPER_INTERNAL_MODEL,
                  requested_model='whisper-1', stream=True, vad_filter=False))
    trace = []
    ten_answers = threading.Event()
    phases = []
    deadline = None

    class Execution(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if value.get('request_id') == 'long':
                phases.append(value['phase'])

    def enqueue_short(index):
        work.put(request(f'short-{index}', 1, 2000 + index))

    class Client:
        def __init__(self, _options):
            pass

        async def transcribe_stream(self, audio):
            nonlocal deadline
            assert audio.audio.model == 'large-v3'
            trace.append('large-v3')
            if trace == ['large-v3']:
                deadline = time.monotonic() + 5
                enqueue_short(0)
                # No SSE output yet, as when a WAV is admitted but inference is slow.
                while not ten_answers.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(.005)
                assert ten_answers.is_set(), 'the web worker monopolized the provider wait'
                trace.append('first WAV complete')
            yield done_event('')

        async def transcribe(self, audio):
            assert audio.model == 'gigaam-v3'
            return 'short'

    class Responses(queue.Queue):
        def put(self, event):
            super().put(event)
            request_id = event.get('request_id', '')
            if request_id.startswith('short-') and 'result' in event:
                assert event['result']['served_model'] == 'gigaam-v3'
                trace.append(request_id)
                index = int(request_id.split('-')[-1])
                if index == 9:
                    if time.monotonic() < deadline:
                        ten_answers.set()
                else:
                    enqueue_short(index + 1)
            elif request_id == 'long' and event.get('final'):
                trace.append('long done')

    monkeypatch.setattr(stub_compute_client, 'HTTPClient', Client)
    monkeypatch.setattr(main, 'OPENAI_DEFAULT_MODEL', 'large-v3')
    responses = Responses()
    stop_at = time.monotonic() + 8
    stop = SimpleNamespace(is_set=lambda: ('long done' in trace and 'short-9' in trace)
                           or time.monotonic() >= stop_at)
    main.model_worker(work, responses, stop, {}, execution_state=Execution())
    assert 'inference' in phases and 'waiting_gpu' not in phases
    assert trace == ['large-v3', *(f'short-{i}' for i in range(10)),
                     'first WAV complete', 'large-v3', 'large-v3', 'long done']
    assert all('error' not in event for event in responses.queue)
