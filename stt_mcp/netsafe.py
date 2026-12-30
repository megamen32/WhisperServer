"""Pure address and URL rules for downloads. No I/O, no clock, no environment."""
from __future__ import annotations

import ipaddress
from typing import Iterable, NamedTuple, Optional, Sequence
from urllib.parse import quote, urljoin, urlsplit

HTTP_SCHEMES = ("http", "https")
DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_REDIRECTS = 5
_SHARED_NET = ipaddress.ip_network("100.64.0.0/10")


class UrlError(ValueError):
    """A link that must not be fetched. The message is safe to show."""


class HttpTarget(NamedTuple):
    scheme: str
    host: str
    port: int
    path: str


def unwrap_address(text: str):
    """Parses an IP text; strips a zone id and unwraps IPv4-mapped IPv6."""
    ip = ipaddress.ip_address(text.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def is_public_address(text: str) -> bool:
    try:
        ip = unwrap_address(text)
    except ValueError:
        return False
    if ip.version == 4 and ip in _SHARED_NET:
        return False
    if getattr(ip, "is_site_local", False):
        return False
    return bool(ip.is_global) and not ip.is_multicast


def host_allowed(host: str, patterns: Iterable[str]) -> bool:
    """Exact hostname, or '*.suffix' for any subdomain of suffix (not the bare suffix)."""
    name = host.lower().rstrip(".")
    for raw in patterns:
        pattern = raw.lower().rstrip(".")
        if pattern.startswith("*."):
            suffix = pattern[1:]
            if name.endswith(suffix) and len(name) > len(suffix):
                return True
        elif name == pattern:
            return True
    return False


def addresses_from_infos(infos: Sequence[tuple]) -> list:
    """Unique IP texts from socket.getaddrinfo results, in order."""
    seen: list = []
    for info in infos:
        address = info[4][0]
        if address not in seen:
            seen.append(address)
    return seen


def addresses_allowed(addresses: Sequence[str], host: str, allow: Sequence[str]) -> bool:
    """Every resolved address must be public, unless the host is on the allowlist."""
    if host_allowed(host, allow):
        return True
    return bool(addresses) and all(is_public_address(a) for a in addresses)


def parse_http_url(url: str) -> HttpTarget:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlError("link is malformed") from exc
    scheme = parts.scheme.lower()
    if scheme not in HTTP_SCHEMES:
        raise UrlError("only http and https links can be fetched")
    if "@" in parts.netloc:
        raise UrlError("links with a user name or password are refused")
    host = parts.hostname
    if not host:
        raise UrlError("link has no host")
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    path = quote(path, safe="/?#[]@!$&'()*+,;=:%-._~")
    return HttpTarget(scheme, host, port or DEFAULT_PORTS[scheme], path)


def redirect_target(current_url: str, location: Optional[str], hops: int) -> str:
    """The next URL for a redirect, validated like any other link."""
    if hops >= MAX_REDIRECTS:
        raise UrlError("too many redirects")
    if not location:
        raise UrlError("redirect without a location")
    following = urljoin(current_url, location)
    parse_http_url(following)
    return following
