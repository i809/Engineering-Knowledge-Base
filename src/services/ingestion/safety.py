"""URL safety for ingestion: public web addresses only (no SSRF into the internal network)."""

import ipaddress
import socket
from typing import Callable, List, Optional
from urllib.parse import urlparse

Resolver = Callable[[str], List[str]]

_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain", ".lan", ".home.arpa")


class UnsafeUrl(ValueError):
    """The URL points somewhere ingestion must never fetch."""


def default_resolver(host: str) -> List[str]:
    try:
        return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    except socket.gaierror as exc:
        raise UnsafeUrl(f"cannot resolve {host}: {exc}") from exc


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    return ip.is_global and not ip.is_multicast


def check_public_url(url: str, resolver: Optional[Resolver] = None) -> str:
    """Return the hostname if `url` is http(s) and every address it resolves to is public."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeUrl(f"scheme not allowed: {parsed.scheme or 'none'}")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise UnsafeUrl("URL has no host")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if not _is_public(host):
            raise UnsafeUrl(f"private or reserved address: {host}")
        return host

    if host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
        raise UnsafeUrl(f"internal hostname: {host}")
    addresses = (resolver or default_resolver)(host)
    if not addresses:
        raise UnsafeUrl(f"{host} does not resolve")
    for address in addresses:
        if not _is_public(address):
            raise UnsafeUrl(f"{host} resolves to a private address ({address})")
    return host


def in_domain(host: str, approved_domain: str) -> bool:
    approved = approved_domain.lower().lstrip(".")
    return host == approved or host.endswith("." + approved)
