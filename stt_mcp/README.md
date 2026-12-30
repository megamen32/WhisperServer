# stt-mcp

A small stdio MCP server for speech-to-text. It turns an audio or video file (a local
absolute path, or an http(s) link) into text with an OpenAI-compatible
`/audio/transcriptions` engine. Python 3.10+, standard library only. ffmpeg and ffprobe
are external binaries; ffmpeg does the split into 16 kHz mono mp3 parts.

## Tools

- `transcribe({source, language?, wait_seconds?=40})`: creates a job and starts a detached
  worker. Returns `{job_id, status, progress, text?, next_offset?, transcript_file?, error?}`.
- `transcribe_result({job_id, offset?=0, wait_seconds?=40})`: same shape. Text comes in pages
  of 12000 characters; pass `next_offset` as `offset` to read more.

Job states: `queued`, `running`, `done`, `failed`. A job whose worker process is gone is
reported as `failed` with "worker stopped, start again".

## Settings

A JSON file given by the `STT_MCP_CONFIG` environment variable, default
`~/.config/stt-mcp/config.json`. Every key is optional:

| key | default | meaning |
|---|---|---|
| `base_url` | `https://whisper.bezrabotnyi.com/v1` | OpenAI-compatible engine, ends in `/v1` |
| `model` | `gigaam-v3` | model for Russian and unnamed language |
| `other_model` | `whisper-1` | model when another language is named |
| `key_file` | none | file holding the bearer key; without it no Authorization header is sent |
| `state_dir` | `~/.local/state/stt-mcp` | job folders live in `state_dir/jobs` |
| `allow_private_hosts` | `[]` | exact hostnames, or `*.suffix`, that may resolve to private addresses |
| `file_dirs` | `["/tmp", "~/stt-inbox"]` | local paths are read only from these folders (symlinks resolved) |
| `max_bytes` | `1500000000` | size limit for a local file or a download |
| `chunk_seconds` | `45` | length of each part; short, because the speech server is shared |
| `pause_seconds` | `2` | pause between parts, so that others get a turn |
| `long_parts` | `4` | a recording with this many parts waits for any other long one to finish |
| `request_timeout` | `900` | seconds per engine request and per download |
| `keep_days` | `7` | job folders older than this are removed when a new job starts |

Unknown keys are an error. The engine `base_url` is trusted; the download rules below do
not apply to it.

## Download rules

Only http and https; no user name or password in the link; every resolved address must be
globally routable (IPv4-mapped IPv6 is unwrapped, 100.64.0.0/10 is refused) unless the host
is on `allow_private_hosts`. The connection goes to the checked address itself (no second
DNS lookup), with the Host header and the TLS name check kept for the hostname. Up to 5
redirects, each re-checked. No API key is sent to download servers. Proxy environment
variables are ignored. A `text/html` answer is refused.

## Running

Start it from an MCP client as `python3 <checkout>/stt_mcp/server.py`. The server logs only to
stderr.

## Tests

No install is needed. From this folder:

    python3 -m unittest discover -s tests -v

Unit tests cover every pure function without I/O. `tests/test_integration.py` runs the
server over stdio against a fake engine on localhost and a real audio file made by ffmpeg;
it is skipped when ffmpeg is missing.
