"""I1: API auth + enqueue rate limiting.

These exercise the enqueue guard directly (no DB): the guard is the only gated
path, and auth is opt-in (enforced only when API_KEYS is set), while the
per-identity rate limit always applies.
"""

import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))        # src/
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))  # repo root (backend pkg)

import pytest  # noqa: E402
from backend import app as A  # noqa: E402


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    """Clean env + rate-limit state before each test."""
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("ENQUEUE_RATE_LIMIT_PER_HOUR", raising=False)
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    A._enqueue_hits.clear()
    yield
    A._enqueue_hits.clear()


def _via_proxies(client_ip, sent=""):
    """Headers as the backend sees them behind CloudFront → ALB: each proxy
    appends the address it got the request from, after whatever was sent."""
    return {"X-Forwarded-For": ", ".join(filter(None, [sent, client_ip, "130.176.0.1"]))}


def _authorize(headers=None, remote_addr="10.0.0.1"):
    with A.app.test_request_context(headers=headers or {},
                                    environ_base={"REMOTE_ADDR": remote_addr}):
        r = A._authorize_enqueue()
    return "ALLOW" if r is None else r[1]


def test_dev_mode_no_keys_allows(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "30")
    assert _authorize() == "ALLOW"


def test_keys_set_missing_key_401(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret1,secret2")
    assert _authorize() == 401


def test_keys_set_wrong_key_401(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret1")
    assert _authorize({"X-API-Key": "nope"}) == 401


def test_correct_x_api_key_allows(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret1")
    assert _authorize({"X-API-Key": "secret1"}) == "ALLOW"


def test_correct_bearer_allows(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret1")
    assert _authorize({"Authorization": "Bearer secret1"}) == "ALLOW"


def test_rate_limit_trips_after_quota(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "3")
    with A.app.test_request_context(headers=_via_proxies("1.2.3.4")):
        statuses = ["ALLOW" if A._authorize_enqueue() is None else A._authorize_enqueue()[1]
                    for _ in range(3)]
        over = A._authorize_enqueue()
    assert statuses == ["ALLOW", "ALLOW", "ALLOW"]
    assert over is not None and over[1] == 429


def test_rate_limit_is_per_identity(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    assert _authorize(_via_proxies("1.1.1.1")) == "ALLOW"
    assert _authorize(_via_proxies("1.1.1.1")) == 429
    assert _authorize(_via_proxies("2.2.2.2")) == "ALLOW"  # different IP unaffected


def test_rate_limit_disabled_with_zero(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "0")
    with A.app.test_request_context(headers=_via_proxies("1.2.3.4")):
        assert all(A._authorize_enqueue() is None for _ in range(50))


def test_429_body_has_code_and_retry_after(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    with A.app.test_request_context(headers=_via_proxies("5.5.5.5")):
        A._authorize_enqueue()
        resp, code = A._authorize_enqueue()
        body = resp.get_json()
    assert code == 429
    assert body["code"] == "rate_limited"
    assert body["retry_after"] > 0


def test_unrecognised_key_does_not_change_the_bucket(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    client = _via_proxies("1.1.1.1")
    assert _authorize({**client, "X-API-Key": "a"}) == "ALLOW"
    assert _authorize({**client, "X-API-Key": "b"}) == 429
    assert _authorize({**client, "Authorization": "Bearer c"}) == 429
    assert _authorize(client) == 429


def test_configured_keys_have_their_own_buckets(monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret1,secret2")
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    client = _via_proxies("1.1.1.1")
    assert _authorize({**client, "X-API-Key": "secret1"}) == "ALLOW"
    assert _authorize({**client, "X-API-Key": "secret2"}) == "ALLOW"
    assert _authorize({**client, "X-API-Key": "secret1"}) == 429


def test_forwarded_entries_sent_by_the_client_are_ignored(monkeypatch):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    assert _authorize(_via_proxies("1.1.1.1")) == "ALLOW"
    assert _authorize(_via_proxies("1.1.1.1", sent="9.9.9.9")) == 429
    assert _authorize(_via_proxies("1.1.1.1", sent="8.8.8.8, 7.7.7.7")) == 429


@pytest.mark.parametrize("headers", [{}, {"X-Forwarded-For": "9.9.9.9"}])
def test_without_the_proxies_uses_the_connection_address(monkeypatch, headers):
    monkeypatch.setenv("ENQUEUE_RATE_LIMIT_PER_HOUR", "1")
    assert _authorize(headers, remote_addr="127.0.0.1") == "ALLOW"
    assert _authorize(headers, remote_addr="127.0.0.1") == 429
    assert _authorize(headers, remote_addr="127.0.0.2") == "ALLOW"


@pytest.mark.parametrize("hops,expected", [
    ("0", "10.0.0.1"), ("1", "3.3.3.3"), ("2", "2.2.2.2"), ("3", "1.1.1.1"), ("4", "10.0.0.1"),
])
def test_trusted_proxy_hops_picks_the_entry(monkeypatch, hops, expected):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", hops)
    with A.app.test_request_context(headers={"X-Forwarded-For": "1.1.1.1, 2.2.2.2, 3.3.3.3"},
                                    environ_base={"REMOTE_ADDR": "10.0.0.1"}):
        assert A._client_ip() == expected


def test_idle_identities_are_forgotten(monkeypatch):
    now = 10_000.0
    monkeypatch.setattr(A.time, "monotonic", lambda: now)
    assert _authorize(_via_proxies("1.1.1.1")) == "ALLOW"
    now += 1800
    assert _authorize(_via_proxies("2.2.2.2")) == "ALLOW"
    now += 1800
    assert _authorize(_via_proxies("3.3.3.3")) == "ALLOW"
    assert set(A._enqueue_hits) == {"ip:2.2.2.2", "ip:3.3.3.3"}
