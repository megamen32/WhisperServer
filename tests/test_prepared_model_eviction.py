"""A model that the broker evicted while idle must come back for the next request."""
from contextlib import contextmanager

import cudabroker_client.managed as client
import pytest
from prepared_models import cpu_prepared_managed_model


@pytest.mark.parametrize("keep_in_ram", [False, True])
def test_request_after_an_eviction_loads_again(monkeypatch, keep_in_ram):
    events, leases = [], []

    class Lease:
        local_mode = False
        status = "active"

        def touch(self, **kwargs):
            return self.status

        def evict_ack(self):
            events.append("ack")

        def release(self):
            pass

    @contextmanager
    def lease_context(*args, **kwargs):
        events.append("lease")
        leases.append(Lease())
        yield leases[-1]

    monkeypatch.setattr(client, "gpu_lease", lease_context)
    monkeypatch.setattr(client, "memory_allocated_mb", lambda: 0)
    monkeypatch.setattr(client.ManagedModel, "_start_heartbeat", lambda self: None)
    entry = cpu_prepared_managed_model(
        client.ManagedModel,
        prepare=lambda: events.append("prepare") or f"weights {events.count('prepare')}",
        promote=lambda weights: weights,
        discard=lambda weights: None,
        model_id="m",
        vram_mb=1,
        **({"to_ram": lambda model: None, "to_gpu": lambda model: None} if keep_in_ram else {}),
    )
    assert entry.acquire() == "weights 1"
    assert entry.acquire() == "weights 1"
    leases[0].status = "evicted"
    assert entry.acquire() == ("weights 1" if keep_in_ram else "weights 2")
    # The memory is given back first, and the new lease waits for ready weights.
    # Weights kept in RAM are not read again.
    assert events == ["prepare", "lease", "ack", *([] if keep_in_ram else ["prepare"]), "lease"]
    entry.release()
