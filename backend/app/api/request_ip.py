"""Client-address resolution for the per-IP rate limiter.

Trimmed from PCC's module: conductor has no write-guard, so the one question
answered here is the rate limiter's — a spoof-resistant client key. The
backend publishes no host port in the docker deployment: every request arrives
either from inside its own container or from the nginx container (the trusted
reverse proxy). Behind that proxy the key is the **rightmost untrusted**
``X-Forwarded-For`` entry: nginx appends the address it saw (the compose
gateway when a front door such as Caddy sits in front), and the walk skips
hops inside ``TRUSTED_PROXY_IPS`` until it reaches the visitor address the
front door wrote. Entries further left are client-supplied and forgeable, so
we never read past that point.
"""

from __future__ import annotations

from functools import lru_cache
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network

from fastapi import Request

from app.config import get_settings

# ip_network accepts a bare IP ("127.0.0.1" -> /32) or a CIDR ("172.29.0.0/16").
Network = IPv4Network | IPv6Network


@lru_cache(maxsize=8)
def _parse_trusted(raw: str) -> tuple[Network, ...]:
    """Parse the comma-separated TRUSTED_PROXY_IPS value into networks.

    Cached on the raw string so we don't re-parse on every request; the tiny
    cache turns over only when the setting itself changes (tests, reload).
    Unparseable entries are skipped rather than crashing request handling.
    """
    networks: list[Network] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            networks.append(ip_network(part, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def direct_peer(request: Request) -> str | None:
    """The immediate TCP peer's address (the proxy, or a loopback client)."""
    return request.client.host if request.client else None


def is_trusted_proxy(ip: str | None) -> bool:
    """True when ``ip`` falls inside a configured TRUSTED_PROXY_IPS network."""
    if not ip:
        return False
    networks = _parse_trusted(get_settings().trusted_proxy_ips)
    if not networks:
        return False
    try:
        addr = ip_address(ip)
    except ValueError:
        return False
    return any(addr in net for net in networks)


def resolve_client_ip(request: Request) -> str | None:
    """Spoof-resistant client key for rate limiting.

    Behind a trusted proxy, walk X-Forwarded-For from the right, skipping every
    entry that is itself a trusted proxy (nginx's gateway hop, then any front
    door such as Caddy), and return the first entry that is not: the nearest
    address no trusted hop vouches for. An unparseable entry counts as
    untrusted, so the walk stops and returns it. Entries to its left are
    client-supplied and never read. When every entry is trusted, or the header
    is missing, fall back to the direct peer.
    """
    peer = direct_peer(request)
    if not is_trusted_proxy(peer):
        return peer

    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        entries = [part.strip() for part in forwarded.split(",") if part.strip()]
        for entry in reversed(entries):
            if not is_trusted_proxy(entry):
                return entry
    return peer
