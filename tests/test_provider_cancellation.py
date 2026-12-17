import asyncio
import concurrent.futures
import time
from threading import Event
from types import SimpleNamespace

import pytest

import gigaam_provider as provider


def test_deadline_header_is_unix_milliseconds():
    assert provider._deadline_seconds({'x-mesh-deadline-unix-ms': '1234567'}) == 1234.567
    assert provider._deadline_seconds({}) is None
    with pytest.raises(ValueError):
        provider._deadline_seconds({'x-mesh-deadline-unix-ms': 'invalid'})


def test_cancel_before_whisper_worker_does_not_acquire_or_infer(monkeypatch):
    cancelled = Event()
    cancelled.set()
    class Entry:
        def acquire(self, **kwargs):
            pytest.fail('cancelled request acquired')
    monkeypatch.setattr(provider.state, 'whisper', Entry())
    with pytest.raises(provider.RequestCancelled):
        provider._whisper_events(b'', None, {}, cancelled, object())


def test_disconnect_sends_cancellation(monkeypatch):
    class Request:
        async def is_disconnected(self): return True
    cancelled = Event()
    seen = []
    class Acquisition:
        def cancel(self): seen.append('cancel')
    asyncio.run(provider._watch_request(Request(), None, cancelled, Acquisition()))
    assert cancelled.is_set()
    assert seen == ['cancel']


def test_expired_deadline_sends_cancellation():
    class Request:
        async def is_disconnected(self): return False
    cancelled = Event()
    seen = []
    class Acquisition:
        def cancel(self): seen.append('cancel')
    asyncio.run(provider._watch_request(Request(), time.time() - 1, cancelled, Acquisition()))
    assert cancelled.is_set()
    assert seen == ['cancel']


def test_cancel_after_grant_retains_lease_if_release_unconfirmed(monkeypatch):
    monkeypatch.setattr(provider, '_unresolved_acquisitions', [])
    monkeypatch.setattr(provider, '_blocked_identities', set())
    from cudabroker_client.transport import TransportResponse
    from cudabroker_client.lease import LeaseHandle
    class Transport:
        def post(self, path, payload): return TransportResponse(False, {})
    lease = LeaseHandle('lease', Transport())
    cancelled = Event()
    class Entry:
        def __init__(self): self.lease = lease
        def acquire(self, **kwargs): cancelled.set()
        def release(self): self.lease = None
    class Acquisition:
        payload = dict(model_id='model', client_id='client', worker_id='worker', request_id='request')
        @staticmethod
        def _release_confirmed(lease): return False
    before = len(provider._unresolved_acquisitions)
    with pytest.raises(provider.RequestCancelled):
        provider._acquire_for_request(Entry(), cancelled, Acquisition())
    assert len(provider._unresolved_acquisitions) == before + 1
    assert provider._unresolved_acquisitions[-1].lease is lease


def test_cancel_after_grant_releases_without_inference(monkeypatch):
    cancelled = Event()
    calls = []
    lease = object()
    class Entry:
        def __init__(self): self.lease = lease
        def acquire(self, **kwargs): cancelled.set()
        def release(self): calls.append('released')
        def inference(self): pytest.fail('must not infer')
    class Acquisition:
        @staticmethod
        def _release_confirmed(value):
            assert value is lease
            calls.append('confirmed')
            return True
    monkeypatch.setattr(provider.state, 'whisper', Entry())
    with pytest.raises(provider.RequestCancelled):
        provider._whisper_events(b'audio', None, {}, cancelled, Acquisition())
    assert calls == ['released', 'confirmed']


def test_queued_cancel_never_runs_inference_and_next_request_proceeds(monkeypatch):
    from contextlib import contextmanager
    from cudabroker_client import CancellableAcquisition
    from cudabroker_client.managed import AcquisitionError
    from cudabroker_client.transport import TransportResponse

    entered = Event()
    calls = []
    inference = []
    class Transport:
        def post(self, path, payload):
            calls.append((path, dict(payload)))
            if path == '/v1/cancel':
                return TransportResponse(True, {'status': 'cancelled'})
            entered.set()
            return TransportResponse(True, {'status': 'queued'})
    class Entry:
        def acquire(self, *, cancellation, acquisition, cancel_check):
            outcome = acquisition.acquire()
            if outcome.status != 'granted':
                raise AcquisitionError(outcome)
        def release(self): pass
        def touch(self, **kwargs): pass
        @contextmanager
        def inference(self):
            inference.append(True)
            yield SimpleNamespace(transcribe=lambda *args, **kwargs: (iter([]), SimpleNamespace(language='en', language_probability=1)))
    entry = Entry()
    monkeypatch.setattr(provider.state, 'whisper', entry)
    transport = Transport()
    acquisition = CancellableAcquisition('mesh-whisper-large-v3', client_id='test-client', worker_id='test-worker', request_id='test-request', transport=transport)
    cancelled = Event()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        future = pool.submit(provider._whisper_events, b'audio', None, {}, cancelled, acquisition)
        assert entered.wait(2)
        cancelled.set()
        assert acquisition.cancel().status == 'cancelled'
        with pytest.raises(provider.RequestCancelled):
            future.result(timeout=2)
    identity = next(payload for path, payload in calls if path == '/v1/cancel')
    assert identity == {'model_id': 'mesh-whisper-large-v3', 'client_id': 'test-client', 'worker_id': 'test-worker', 'request_id': 'test-request'}
    assert not inference
    assert acquisition._lease is None
    print('cancelled_while_queued=True inference_started_after_cancellation=False')

    class Next:
        def acquire(self): return SimpleNamespace(status='granted')
    provider._whisper_events(b'audio', None, {}, Event(), Next())
    assert inference == [True]
