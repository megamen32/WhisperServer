"""MCP tool descriptions (tools/list). Text here is what the model reads."""
from __future__ import annotations

_HOW_TO = (
    " For a file on another machine, pass a BezHands file download link as source."
    " A long recording returns status running: call transcribe_result with the job_id"
    " until the status is done or failed. No API key is needed."
    " The default model knows Russian: pass language (en, de...) for other languages."
)

def tool_schemas(file_dirs: list) -> list:
    """Pure: the tool list, naming the folders local files may come from."""
    where = " or ".join(file_dirs)
    return [
        {
            "name": "transcribe",
            "description": (
                "Transcribe speech from an audio or video file to text. source is an http(s) URL"
                f" or an absolute path on this server under {where}." + _HOW_TO
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": f"http(s) URL of the file, or an absolute path under {where}.",
                    },
                    "language": {
                        "type": "string",
                        "description": "Optional language code such as ru or en.",
                    },
                    "wait_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 50,
                        "default": 40,
                        "description": "How long to wait for the result before returning.",
                    },
                },
                "required": ["source"],
                "additionalProperties": False,
            },
        },
        {
            "name": "transcribe_result",
            "description": (
                "Get the status and text of a transcription job started with transcribe. The text"
                " comes in pages of 12000 characters; pass next_offset as offset to read more."
                + _HOW_TO
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "job_id returned by transcribe."},
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Character offset of the page; use next_offset.",
                    },
                    "wait_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 50,
                        "default": 40,
                        "description": "How long to wait for the job to finish before returning.",
                    },
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
        },
    ]


TOOL_SCHEMAS = tool_schemas(["/tmp", "~/stt-inbox"])
