"""Settings. Pure merge and validation; load_settings is the only effect (one file read)."""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

DEFAULT_CONFIG_RELPATH = os.path.join(".config", "stt-mcp", "config.json")

DEFAULTS: dict = {
    "base_url": "https://whisper.bezrabotnyi.com/v1",
    "model": "gigaam-v3",
    "other_model": "whisper-1",
    "key_file": None,
    "state_dir": "~/.local/state/stt-mcp",
    "allow_private_hosts": [],
    "file_dirs": ["/tmp", "~/stt-inbox"],
    "max_bytes": 1_500_000_000,
    "chunk_seconds": 45,
    "pause_seconds": 2,
    "long_parts": 4,
    "request_timeout": 900,
    "keep_days": 7,
}

_INT_MINIMUM = {"max_bytes": 1, "chunk_seconds": 1, "request_timeout": 1, "keep_days": 0, "pause_seconds": 0, "long_parts": 1}
_TEXT_KEYS = ("base_url", "model", "other_model", "state_dir")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ConfigError(ValueError):
    """A settings problem; the message is safe to show (never contains a key)."""


def config_path(env_value: Optional[str], home: str) -> str:
    if env_value:
        return env_value
    return os.path.join(home, DEFAULT_CONFIG_RELPATH)


def expand_home(path: str, home: str) -> str:
    if path == "~" or path.startswith("~/"):
        return home + path[1:]
    return path


def parse_config_text(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ConfigError("config file is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ConfigError("config file must hold a JSON object")
    return data


def _validate(cfg: Mapping[str, Any]) -> None:
    for key in _TEXT_KEYS:
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ConfigError(f"{key} must be a non-empty string")
    if not cfg["base_url"].startswith(("http://", "https://")):
        raise ConfigError("base_url must start with http:// or https://")
    try:
        url = urlsplit(cfg["base_url"])
        url.port  # raises ValueError on a bad port
    except ValueError as exc:
        raise ConfigError("base_url has a bad address") from exc
    if not url.hostname:
        raise ConfigError("base_url must name a host")
    key_file = cfg["key_file"]
    if key_file is not None and (not isinstance(key_file, str) or not key_file):
        raise ConfigError("key_file must be a path string or null")
    if key_file is not None and url.scheme == "http" and url.hostname not in _LOOPBACK:
        raise ConfigError("base_url must be https when a key is sent to another host")
    hosts = cfg["allow_private_hosts"]
    if not isinstance(hosts, list) or not all(isinstance(h, str) for h in hosts):
        raise ConfigError("allow_private_hosts must be a list of strings")
    dirs = cfg["file_dirs"]
    if not isinstance(dirs, list) or not all(isinstance(d, str) and d for d in dirs):
        raise ConfigError("file_dirs must be a list of paths")
    for key, minimum in _INT_MINIMUM.items():
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ConfigError(f"{key} must be an integer >= {minimum}")


def merge_config(defaults: Mapping[str, Any], overrides: Mapping[str, Any], home: str) -> dict:
    unknown = sorted(set(overrides) - set(defaults))
    if unknown:
        raise ConfigError(f"unknown setting: {unknown[0]}")
    cfg = {key: value for key, value in defaults.items()}
    cfg.update(overrides)
    _validate(cfg)
    cfg["allow_private_hosts"] = list(cfg["allow_private_hosts"])
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    cfg["file_dirs"] = [expand_home(d, home) for d in cfg["file_dirs"]]
    cfg["state_dir"] = expand_home(cfg["state_dir"], home)
    if cfg["key_file"] is not None:
        cfg["key_file"] = expand_home(cfg["key_file"], home)
    return cfg


def load_settings(env_value: Optional[str], home: str) -> dict:
    """Effect: reads the config file if it exists. Returns a plain dict."""
    path = config_path(env_value, home)
    overrides: dict = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            overrides = parse_config_text(handle.read())
    return merge_config(DEFAULTS, overrides, home)
