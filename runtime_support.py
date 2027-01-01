"""Small runtime helpers; importing this module never imports a model backend."""
from __future__ import annotations

from collections import deque
import importlib
import logging
import math
import os
from pathlib import Path
import threading
import time

logger = logging.getLogger(__name__)


class LazyImport:
    """Resolve a module or one exported object only when it is used."""
    def __init__(self, module, name=None):
        self.module, self.name, self._resolved = module, name, None

    def _load(self):
        if self._resolved is None:
            module = importlib.import_module(self.module)
            self._resolved = getattr(module, self.name) if self.name else module
        return self._resolved

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)


def cuda_device_visible():
    """Select an initial default without initializing CUDA in the HTTP process."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return False
    return Path("/dev/nvidiactl").exists()


class RestartBudget:
    """Bound restart attempts in a rolling window, with finite backoff."""
    def __init__(self, limit=3, window=300.0, base_delay=1.0, max_delay=30.0,
                 clock=time.monotonic):
        self.limit = max(1, int(limit))
        self.window = max(.01, float(window))
        self.base_delay = max(0.0, float(base_delay))
        self.max_delay = max(self.base_delay, float(max_delay))
        self.clock = clock
        self.attempts = deque()

    def _prune(self):
        now = self.clock()
        while self.attempts and self.attempts[0] <= now - self.window:
            self.attempts.popleft()
        return now

    def delay(self):
        now = self._prune()
        backoff = min(self.max_delay, self.base_delay * 2 ** min(len(self.attempts), 10))
        if len(self.attempts) >= self.limit:
            return max(backoff, self.attempts[0] + self.window - now)
        return backoff

    def record(self):
        now = self._prune()
        self.attempts.append(now)

    def count(self):
        self._prune()
        return len(self.attempts)


# These budgets cover lack of real progress in one phase, not total job time.
PHASE_TIMEOUTS = {
    "preparing": 300.0,
    "preparing_cpu": 900.0,
    "waiting_gpu": 900.0,
    "loading_gpu": 300.0,
    "inference": 600.0,
    "diarization": 3600.0,
}


class WorkerExecution:
    """Publish active quanta and independent work that outlives a quantum.

    Queue.put uses a feeder thread and can lose the final active-task marker on
    a crash. A Manager dict assignment returns only after the snapshot is stored.
    Progress is work completed, never a clock/heartbeat. Checkpoint is a monotonic
    durable watermark that can be compared across retries of the same job.
    """
    def __init__(self, shared=None):
        self.shared = shared
        initial = shared.get("snapshot", {}) if shared is not None else {}
        self.generation = initial.get("generation", 0)
        self.snapshot = {"generation": self.generation, "phase": "idle"}
        self._background = {}
        self._background_lock = threading.Lock()
        if self.shared is not None:
            self.shared["background"] = {}

    def _publish(self, snapshot):
        self.snapshot = snapshot
        if self.shared is not None:
            self.shared["snapshot"] = snapshot

    def enter(self, request_id, job_key, phase, *, unit=None, progress=None, checkpoint=None):
        if phase not in PHASE_TIMEOUTS:
            raise ValueError(f"Unknown worker phase: {phase}")
        self._publish({
            "generation": self.generation, "request_id": request_id,
            "job_key": list(job_key) if job_key is not None else None,
            "phase": phase, "unit": str(unit) if unit is not None else None,
            "progress": progress, "checkpoint": max(0, int(checkpoint or 0)),
        })

    def phase(self, phase):
        if self.snapshot.get("phase") == "idle":
            return
        if phase not in PHASE_TIMEOUTS:
            raise ValueError(f"Unknown worker phase: {phase}")
        if phase != self.snapshot["phase"]:
            self._publish(dict(self.snapshot, phase=phase, progress=None))

    def advance(self, progress=None, *, checkpoint=None):
        if self.snapshot.get("phase") == "idle":
            return
        snapshot = dict(self.snapshot)
        if progress is not None:
            snapshot["progress"] = progress
        if checkpoint is not None:
            snapshot["checkpoint"] = max(snapshot.get("checkpoint", 0), int(checkpoint))
        if snapshot != self.snapshot:
            self._publish(snapshot)

    def _publish_background(self):
        if self.shared is not None:
            self.shared["background"] = {
                request_id: dict(snapshot) for request_id, snapshot in self._background.items()
            }

    def background_enter(self, request_id, job_key, phase, *, unit=None,
                         progress=None, checkpoint=None):
        if phase not in PHASE_TIMEOUTS:
            raise ValueError(f"Unknown worker phase: {phase}")
        snapshot = {
            "generation": self.generation, "request_id": request_id,
            "job_key": list(job_key) if job_key is not None else None,
            "phase": phase, "unit": str(unit) if unit is not None else None,
            "progress": progress, "checkpoint": max(0, int(checkpoint or 0)),
        }
        with self._background_lock:
            self._background[request_id] = snapshot
            self._publish_background()

    def background_phase(self, request_id, phase):
        if phase not in PHASE_TIMEOUTS:
            raise ValueError(f"Unknown worker phase: {phase}")
        with self._background_lock:
            snapshot = self._background.get(request_id)
            if snapshot is not None and phase != snapshot["phase"]:
                self._background[request_id] = dict(snapshot, phase=phase, progress=None)
                self._publish_background()

    def background_advance(self, request_id, progress=None, *, checkpoint=None):
        with self._background_lock:
            snapshot = self._background.get(request_id)
            if snapshot is None:
                return
            updated = dict(snapshot)
            if progress is not None:
                updated["progress"] = progress
            if checkpoint is not None:
                updated["checkpoint"] = max(updated.get("checkpoint", 0), int(checkpoint))
            if updated != snapshot:
                self._background[request_id] = updated
                self._publish_background()

    def background_idle(self, request_id):
        with self._background_lock:
            if request_id in self._background:
                del self._background[request_id]
                self._publish_background()

    def idle(self):
        self._publish({"generation": self.generation, "phase": "idle"})


class PhaseWatchdog:
    """Timeout unchanged work boundaries without treating liveness as progress."""
    def __init__(self, budgets=None, *, clock=time.monotonic):
        self.budgets = dict(PHASE_TIMEOUTS)
        if budgets is not None:
            self.budgets.update(budgets)
        if any(not math.isfinite(float(value)) or float(value) <= 0 for value in self.budgets.values()):
            raise ValueError("worker phase timeouts must be finite and positive")
        self.clock = clock
        self._lanes = {}

    @classmethod
    def from_environment(cls, **kwargs):
        return cls({phase: float(os.getenv(f"WHISPER_WATCHDOG_{phase.upper()}_SECONDS", default))
                    for phase, default in PHASE_TIMEOUTS.items()}, **kwargs)

    def observe(self, snapshot, generation, *, lane="active"):
        # Old-generation snapshots cannot revive attribution or their deadlines.
        if not isinstance(snapshot, dict) or snapshot.get("generation") != generation:
            return None
        phase = snapshot.get("phase")
        if phase == "idle":
            self._lanes.pop(lane, None)
            return None
        if phase not in self.budgets or not snapshot.get("request_id"):
            return None
        token = (generation, snapshot.get("request_id"), snapshot.get("job_key"),
                 phase, snapshot.get("unit"), snapshot.get("progress"),
                 snapshot.get("checkpoint", 0))
        now = self.clock()
        current = self._lanes.get(lane)
        since = current["since"] if current is not None and current["token"] == token else now
        current = {"token": token, "since": since, "snapshot": dict(snapshot)}
        self._lanes[lane] = current
        if now - since >= self.budgets[phase]:
            return dict(snapshot, reason="phase_timeout")
        return None

    def observe_background(self, snapshots, generation):
        """Observe each pending background request on its own independent deadline."""
        snapshots = snapshots if isinstance(snapshots, dict) else {}
        lanes = {("background", request_id) for request_id in snapshots}
        for lane in list(self._lanes):
            if isinstance(lane, tuple) and len(lane) == 2 and lane[0] == "background" and lane not in lanes:
                self.observe({"generation": generation, "phase": "idle"}, generation, lane=lane)
        failures = []
        for request_id, snapshot in snapshots.items():
            lane = ("background", request_id)
            failure = self.observe(snapshot, generation, lane=lane)
            if failure is not None:
                failures.append((self._lanes[lane]["since"], failure))
        return min(failures, key=lambda item: item[0], default=(None, None))[1]

    def view(self):
        if not self._lanes:
            return {"phase": "idle", "stalled_seconds": None, "timeout_seconds": None}
        now = self.clock()
        current = min(
            self._lanes.values(),
            key=lambda lane: lane["since"] + self.budgets[lane["snapshot"]["phase"]],
        )
        phase = current["snapshot"]["phase"]
        return {"phase": phase, "stalled_seconds": max(0.0, round(now - current["since"], 2)),
                "timeout_seconds": self.budgets[phase]}


class IdleModelCache:
    """Keep at most one CPU model, bounded by measured tensor bytes and TTL."""
    def __init__(self, ttl=300.0, max_bytes=1024 ** 3, clock=time.monotonic):
        self.ttl = max(0.0, float(ttl))
        self.max_bytes = max(0, int(max_bytes))
        self.clock = clock
        self.model = None
        self.expires = 0.0
        self.bytes = 0

    @staticmethod
    def _dispose(model):
        try:
            model.unload()
        except Exception:
            logger.warning("Could not discard idle CPU model", exc_info=True)

    def clear(self):
        model, self.model = self.model, None
        self.bytes, self.expires = 0, 0.0
        if model is not None:
            self._dispose(model)

    def prune(self):
        if self.model is not None and self.clock() >= self.expires:
            self.clear()

    def take(self):
        self.prune()
        model, self.model = self.model, None
        self.bytes, self.expires = 0, 0.0
        return model

    def put(self, model):
        self.clear()
        try:
            size = int(model.cpu_size_bytes())
        except Exception:
            size = 0
        if (str(getattr(model, "device", "")) != "cpu" or self.ttl <= 0
                or size <= 0 or size > self.max_bytes):
            self._dispose(model)
            return False
        self.model, self.bytes = model, size
        self.expires = self.clock() + self.ttl
        return True
