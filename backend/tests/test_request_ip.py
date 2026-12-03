from __future__ import annotations

import pytest
from starlette.requests import Request

from app.api import request_ip
from app.config import Settings


def make_request(host: str | None, headers: dict[str, str] | None = None) -> Request:
    """Build a minimal ASGI request with a given peer and headers, no app needed."""
    scope: dict[str, object] = {
        "type": "http",
        "client": (host, 12345) if host is not None else None,
        "headers": [
            (key.lower().encode(), value.encode()) for key, value in (headers or {}).items()
        ],
    }
    return Request(scope)


def test_no_trust_returns_direct_peer_and_ignores_xff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(request_ip, "get_settings", lambda: Settings())
    req = make_request("192.168.1.50", {"X-Forwarded-For": "127.0.0.1"})
    assert request_ip.resolve_client_ip(req) == "192.168.1.50"


def test_missing_client_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request_ip, "get_settings", lambda: Settings())
    assert request_ip.resolve_client_ip(make_request(None)) is None


# --- resolve_client_ip: rightmost untrusted walk ---------------------------


@pytest.fixture
def subnet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trust the compose subnet, as the deployed TRUSTED_PROXY_IPS does."""
    settings = Settings(trusted_proxy_ips="172.29.0.0/16")
    monkeypatch.setattr(request_ip, "get_settings", lambda: settings)


def test_gateway_proxied_visitor_is_the_key(subnet: None) -> None:
    # Caddy wrote the visitor; nginx appended the compose gateway it saw.
    req = make_request("172.29.0.2", {"X-Forwarded-For": "203.0.113.7, 172.29.0.1"})
    assert request_ip.resolve_client_ip(req) == "203.0.113.7"


def test_direct_lan_client_is_the_key(subnet: None) -> None:
    # The peer is not a trusted proxy, so its header is never read.
    req = make_request("192.168.1.50", {"X-Forwarded-For": "172.29.0.1"})
    assert request_ip.resolve_client_ip(req) == "192.168.1.50"


def test_forged_leading_entries_are_never_the_key(subnet: None) -> None:
    req = make_request("172.29.0.2", {"X-Forwarded-For": "forged, 203.0.113.7, 172.29.0.1"})
    assert request_ip.resolve_client_ip(req) == "203.0.113.7"


def test_all_trusted_chain_falls_back_to_peer(subnet: None) -> None:
    req = make_request("172.29.0.2", {"X-Forwarded-For": "172.29.0.9, 172.29.0.1"})
    assert request_ip.resolve_client_ip(req) == "172.29.0.2"


def test_empty_header_falls_back_to_peer(subnet: None) -> None:
    req = make_request("172.29.0.2", {"X-Forwarded-For": " , "})
    assert request_ip.resolve_client_ip(req) == "172.29.0.2"


def test_unparseable_entry_is_untrusted_and_stops_the_walk(subnet: None) -> None:
    req = make_request("172.29.0.2", {"X-Forwarded-For": "203.0.113.7, garbage, 172.29.0.1"})
    assert request_ip.resolve_client_ip(req) == "garbage"
