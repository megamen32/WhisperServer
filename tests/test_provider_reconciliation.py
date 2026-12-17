import asyncio
import time
from types import SimpleNamespace

import pytest

import gigaam_provider as provider


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.setattr(provider, '_unresolved_acquisitions', [])
    monkeypatch.setattr(provider, '_blocked_identities', set())
    monkeypatch.setattr(provider, 'RECONCILE_BACKOFF_SECONDS', 0)


def acquisition(request_id='request'):
    return SimpleNamespace(payload=dict(model_id='model', client_id='client', worker_id='worker', request_id=request_id),
                           transport=SimpleNamespace(config=SimpleNamespace(url='http://broker')))


def test_retry_then_confirm_absent(monkeypatch):
    calls = []
    async def request(acq, method, path, payload, timeout):
        calls.append(path)
        if path == '/v1/release' and calls.count(path) == 1:
            raise TimeoutError()
        if method == 'POST': return {'status': 'cancelled'}
        return {'active_leases': [{'lease_id': 'lease'}] if calls.count('/v1/release') == 1 else [], 'queue': []}
    monkeypatch.setattr(provider, '_broker_request', request)
    acq = acquisition()
    provider._retain_unresolved(acq, SimpleNamespace(lease_id='lease'))
    asyncio.run(provider._reconcile_pending())
    assert calls.count('/v1/cancel') == 2
    assert calls.count('/v1/release') == 2
    assert not provider._unresolved_acquisitions
    with pytest.raises(provider.RequestCancelled):
        provider._acquire_for_request(object(), __import__('threading').Event(), acq)


def test_tombstone_is_resolved(monkeypatch):
    async def request(acq, method, path, payload, timeout):
        return {'status': 'not_found'} if method == 'POST' else {'active_leases': [], 'queue': []}
    monkeypatch.setattr(provider, '_broker_request', request)
    provider._retain_unresolved(acquisition(), None)
    asyncio.run(provider._reconcile_pending())
    assert not provider._unresolved_acquisitions


def test_queued_is_retained_and_housekeeping_retries(monkeypatch):
    acq = acquisition()
    lease = object()
    queued = True
    async def request(acq, method, path, payload, timeout):
        if method == 'POST': return {'status': 'running'} if queued else {'status': 'cancelled'}
        return {'active_leases': [], 'queue': [acq.payload] if queued else []}
    monkeypatch.setattr(provider, '_broker_request', request)
    provider._retain_unresolved(acq, lease)
    asyncio.run(provider._reconcile_pending())
    assert provider._unresolved_acquisitions[0].lease is lease
    assert asyncio.run(provider.health())['unresolved_leases'] == 1
    queued = False
    asyncio.run(provider._reconcile_pending())
    assert not provider._unresolved_acquisitions


def test_transport_timeout_is_bounded(monkeypatch):
    async def request(*args):
        await asyncio.sleep(10)
    monkeypatch.setattr(provider, '_broker_request', request)
    monkeypatch.setattr(provider, 'RECONCILE_TOTAL_SECONDS', 0.05)
    monkeypatch.setattr(provider, 'RECONCILE_CALL_SECONDS', 0.02)
    provider._retain_unresolved(acquisition(), object())
    start = time.monotonic()
    asyncio.run(provider._reconcile_pending())
    assert time.monotonic() - start < 0.3
    assert len(provider._unresolved_acquisitions) == 1


def test_retention_cap(monkeypatch, caplog):
    monkeypatch.setattr(provider, 'RECONCILE_MAX_UNRESOLVED', 2)
    for i in range(3): provider._retain_unresolved(acquisition(str(i)), object())
    assert [entry.identity['request_id'] for entry in provider._unresolved_acquisitions] == ['1', '2']
    assert '0' in caplog.text


def test_failed_acquisition_reconciles_before_request_returns(monkeypatch):
    from cudabroker_client.lease import AcquisitionOutcome
    from cudabroker_client.managed import AcquisitionError
    lease = object()
    acq = acquisition()
    class Request:
        async def is_disconnected(self): return False
    class Entry:
        def acquire(self, **kwargs):
            raise AcquisitionError(AcquisitionOutcome('unknown', lease))
    seen = []
    async def request(acq, method, path, payload, timeout):
        seen.append((method, path))
        return {'status': 'cancelled'} if method == 'POST' else {'active_leases': [], 'queue': []}
    monkeypatch.setattr(provider, '_broker_request', request)
    def worker(cancelled, acquisition):
        provider._acquire_for_request(Entry(), cancelled, acquisition)
        pytest.fail('must not infer')
    with pytest.raises(AcquisitionError):
        asyncio.run(provider._run_request(Request(), None, acq, worker))
    assert seen == [('POST', '/v1/cancel'), ('GET', '/v1/status')]
    assert not provider._unresolved_acquisitions


def test_reconcile_against_broker_asgi_without_network(monkeypatch):
    import httpx
    import cudabroker.server as server
    from cudabroker.config import BrokerConfig
    from cudabroker.policy import Policy
    from cudabroker.store import BrokerStore, ModelInfo

    store = BrokerStore()
    store.register(ModelInfo('model', 'client', declared_vram_mb=10))
    policy = Policy(store, BrokerConfig(strict=True))
    monkeypatch.setattr(server, 'store', store)
    monkeypatch.setattr(server, 'policy', policy)
    acq = acquisition()
    lease = policy.acquire(**acq.payload).lease
    async def request(acq, method, path, payload, timeout):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://test') as client:
            response = await client.request(method, path, json=payload)
            response.raise_for_status()
            return response.json()
    monkeypatch.setattr(provider, '_broker_request', request)
    provider._retain_unresolved(acq, lease)
    asyncio.run(provider._reconcile_pending())
    assert not provider._unresolved_acquisitions
    assert lease.status == 'released'
    assert policy.acquire(**acq.payload).status == 'cancelled'
