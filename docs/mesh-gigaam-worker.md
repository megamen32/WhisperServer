# Private MeshCompute GigaAM worker

The web process uses `WHISPER_GIGAAM_MESH_URL` and
`WHISPER_GIGAAM_MESH_TOKEN` for GigaAM-v3 only. If no dedicated URL is
configured, the original `WHISPER_COMPUTE_URL` and
`WHISPER_COMPUTE_TOKEN` remain supported. Explicit large-v3 and Community-1
continue using their existing routing. The web default is GigaAM when the
remote route is configured, even without a visible local GPU.

Build and seal the exact committed WhisperServer runtime with its existing
locked GPU dependencies and model revision. Configure the worker image's
entrypoint as its sealed Python interpreter running
`scripts/runtime.py mesh-provider --port 9000`. The legacy `provider`
command remains loopback-only and supports its original multipart routes.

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
invoke = { kind = "http", port = 9000, path = "/mesh/gigaam", health_path = "/health" }
env = { WHISPER_MESH_GIGAAM_WORKER = "1", CUDABROKER_REQUIRED = "1", CUDABROKER_URL = "<existing-private-broker-url>", GIGAAM_PROVIDER_TTL_SECONDS = "120" }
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
only after decode. Readiness doesn't allocate model weights. First decode
takes the broker lease, idle housekeeping releases it (default 120 s).
MeshCore idle container removal provides process-level scale-to-zero;
the provider does not terminate its own process. Cancellation and unresolved
broker leases use the existing provider reconciliation path. No automatic
alternative model or local decode fallback is introduced.
