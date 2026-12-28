# Private MeshCompute GigaAM worker

The web process uses `WHISPER_GIGAAM_MESH_URL` and
`WHISPER_GIGAAM_MESH_TOKEN` for GigaAM-v3 only. If no dedicated URL is
configured, the original `WHISPER_COMPUTE_URL` and
`WHISPER_COMPUTE_TOKEN` remain supported. Explicit large-v3 and Community-1
continue using their existing routing. The web default is GigaAM when the
remote route is configured, even without a visible local GPU.

Build and seal the exact committed WhisperServer runtime via the existing
ServersAdministartion `ops/k3s-edge/whisper/build.sh <integrated-main-sha>`
release pipeline. It archives the published revision together with Compute
Client `5fa1ccadeaacfcd0e9dd847663da8a2f1943afef` and BYOK, verifies the
sealed GPU base, then builds `local/whisper:<sha>` on 88. The image already
has the entrypoint `python scripts/runtime.py`; its Mesh job command arguments
are `mesh-provider --port 9000`. Reuse only verified images and compatible
host caches; the current build script targets 88, not the whole worker roster.
The legacy `provider` command remains loopback-only and supports its original
multipart routes.

Example **operator-side** MeshCore host job configuration (requires an
already authorized, compatible GPU worker and existing private broker
connectivity; not automatically installed):

```toml
[jobs."stt:gigaam-v3"]
image = "<sealed-whisper-worker-image-digest>"
vram_mb = 2000
ram_mb = 4096
concurrency = 1
idle_unload_s = 120
startup_s = 300
invoke = { kind = "http", port = 9000, path = "/mesh/gigaam", health_path = "/health", args = ["mesh-provider", "--port", "9000"] }
env = { WHISPER_MESH_GIGAAM_WORKER = "1", CUDABROKER_REQUIRED = "1", CUDABROKER_URL = "<existing-private-broker-url>" }
```

The job runtime must retain its existing roster peer admission and private
loopback publication. The worker app is not an authenticated public API.
Do not publish the container port externally, mount the Docker socket, grant
new privileges, or expose the broker. Validate that the chosen job network
cannot be reached by untrusted workloads. The sealed `mesh-provider`
command requires explicit opt-in and refuses CPU fallback or unmanaged GPU.
Broker reservations and runtime job budget must be coherent on each host.

The worker accepts only `POST /mesh/gigaam` JSON with exactly
`{"model":"gigaam-v3","audio_base64":"..."}`, one prepared mono PCM s16le
16 kHz WAV of at most 20 seconds and 1 MiB. It returns `{"text":"..."}`
only after decode. Readiness doesn't allocate model weights. The private
worker ignores the shared loopback provider's `MESHCOMPUTE_MODELS` standby
settings and serves only GigaAM. First decode takes the broker lease.
The broker can evict an idle lease when other work needs it; MeshCore
idle container removal provides process-level scale-to-zero, and provider
shutdown releases its lease. The provider does not terminate its own process.
Cancellation and unresolved broker leases use the existing provider
reconciliation path. No automatic
alternative model or local decode fallback is introduced.

## Warm-up before a call

The provider (loopback `127.0.0.1:17654`) loads models ahead of time and keeps
them on the GPU:

```
curl -X POST http://127.0.0.1:17654/v1/warm \
  -H 'Content-Type: application/json' \
  -d '{"models": ["gigaam-v3", "large-v3"], "hold_seconds": 120}'
```

It answers once the models have run on a short silence, so wait for the answer
before you dial. Until the hold ends no other model can push them off the card;
after it one can, when it needs the room. Repeat the request to extend the hold (at
most 900 s ahead), for example every minute during a call.

Calls send `whisper-1`; which model answers it depends on
`OPENAI_DEFAULT_MODEL`, so hold that one for the whole call. While `large-v3`
is held, Gemma does not fit next to it on a 12 GB card and waits.

## Standby while large-v3 loads

The provider reads the shared model settings from `MESHCOMPUTE_MODELS`; the file
in use is `deploy/models.json`. A request for `large-v3` waits one second for the
card and is then answered by a loaded CPU model: `gigaam-v3-cpu` for Russian,
a small Whisper for other languages. `large-v3` goes on loading. Requests with
word timestamps wait for `large-v3`. The answer names the model in
`served_model`, has `model_substituted: true`, and is not stored in the cache.
