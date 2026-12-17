import asyncio
import json
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import gigaam_provider as provider
from tests.test_gigaam_provider import make_wav


def test_first_delta_leaves_asgi_before_second_segment(monkeypatch):
    release = Event()
    generated = Event()

    def segments():
        yield SimpleNamespace(text='first', start=0, end=1)
        generated.set()
        release.wait(5)
        yield SimpleNamespace(text='second', start=1, end=2)

    class Entry:
        def acquire(self, **kwargs): pass
        def touch(self, **kwargs): pass
        @contextmanager
        def inference(self):
            yield SimpleNamespace(transcribe=lambda *args, **kwargs: (
                segments(), SimpleNamespace(language='en', language_probability=0.9)))

    class Acquisition:
        def __init__(self, *args, **kwargs): pass
        def cancel(self): return None

    monkeypatch.setattr(provider.state, 'whisper', Entry())
    monkeypatch.setattr(provider, 'CancellableAcquisition', Acquisition)
    boundary = 'test-boundary'
    body = (b'--test-boundary\r\nContent-Disposition: form-data; name="model"\r\n\r\nlarge-v3\r\n'
            b'--test-boundary\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n'
            b'--test-boundary\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n' + make_wav() + b'\r\n--test-boundary--\r\n')

    async def run():
        received = asyncio.Event()
        sent = []
        first_request = True

        async def receive():
            nonlocal first_request
            if first_request:
                first_request = False
                return {'type': 'http.request', 'body': body, 'more_body': False}
            await asyncio.Event().wait()

        async def send(message):
            if message['type'] == 'http.response.body' and message.get('body'):
                sent.append(message['body'])
                received.set()

        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.0'},
                 'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
                 'path': '/v1/audio/transcriptions', 'raw_path': b'/v1/audio/transcriptions',
                 'query_string': b'', 'headers': [(b'content-type', f'multipart/form-data; boundary={boundary}'.encode())],
                 'server': ('test', 80), 'client': ('test', 1), 'root_path': ''}
        task = asyncio.create_task(provider.app(scope, receive, send))
        try:
            try:
                await asyncio.wait_for(received.wait(), 0.5)
                delivered = True
            except asyncio.TimeoutError:
                delivered = False
            print(f'first_delta_delivered_before_release={delivered} second_segment_held={generated.is_set()}')
            assert delivered
            assert json.loads(sent[0].decode()[6:])['delta'] == 'first'
        finally:
            release.set()
            await asyncio.wait_for(task, 5)
        events = [json.loads(chunk.decode()[6:]) for chunk in sent]
        assert [event['type'] for event in events] == [
            'transcript.text.delta', 'transcript.text.delta', 'transcript.text.done']
        assert [event['delta'] for event in events[:2]] == ['first', 'second']
        assert events[-1] == {'type': 'transcript.text.done', 'served_model': 'large-v3',
                              'text': 'firstsecond', 'language': 'en', 'language_probability': 0.9}

    asyncio.run(run())


def test_disconnect_closes_segments_and_inference(monkeypatch):
    calls = []

    def segments():
        try:
            calls.append('first')
            yield SimpleNamespace(text='first', start=0, end=1)
            calls.append('second')
            yield SimpleNamespace(text='second', start=1, end=2)
        finally:
            calls.append('closed')

    class Entry:
        def acquire(self, **kwargs): pass
        def touch(self, active): calls.append(('touch', active))
        @contextmanager
        def inference(self):
            try:
                yield SimpleNamespace(transcribe=lambda *args, **kwargs: (
                    segments(), SimpleNamespace(language='en', language_probability=0.9)))
            finally:
                calls.append('inference-ended')

    class Acquisition:
        def __init__(self, *args, **kwargs): pass
        def cancel(self): calls.append('cancel')

    monkeypatch.setattr(provider.state, 'whisper', Entry())
    monkeypatch.setattr(provider, 'CancellableAcquisition', Acquisition)
    body = (b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\nlarge-v3\r\n'
            b'--b\r\nContent-Disposition: form-data; name="stream"\r\n\r\ntrue\r\n'
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            + make_wav() + b'\r\n--b--\r\n')

    async def run():
        disconnected = asyncio.Event()
        first_request = True

        async def receive():
            nonlocal first_request
            if first_request:
                first_request = False
                return {'type': 'http.request', 'body': body, 'more_body': False}
            await disconnected.wait()
            return {'type': 'http.disconnect'}

        async def send(message):
            if message['type'] == 'http.response.body' and message.get('body'):
                disconnected.set()
                await asyncio.sleep(0.05)

        scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.0'},
                 'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
                 'path': '/v1/audio/transcriptions', 'raw_path': b'/v1/audio/transcriptions',
                 'query_string': b'', 'headers': [(b'content-type', b'multipart/form-data; boundary=b')],
                 'server': ('test', 80), 'client': ('test', 1), 'root_path': ''}
        await asyncio.wait_for(provider.app(scope, receive, send), 5)
        assert 'closed' in calls and 'inference-ended' in calls and ('touch', False) in calls

    asyncio.run(run())
    assert 'first' in calls and 'second' not in calls
    assert 'closed' in calls and 'inference-ended' in calls and ('touch', False) in calls
    print(f'disconnect_cleanup={calls}')
