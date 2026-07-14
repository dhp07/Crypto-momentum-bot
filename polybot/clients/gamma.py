"""
Gamma client — reads the market universe from Polymarket's Gamma API.

Gamma (https://gamma-api.polymarket.com) is Polymarket's public, unauthenticated
metadata service. It answers "what markets exist, what are their outcomes, and
how liquid are they?" — everything the bot needs to pick a universe before it
ever looks at an order book.

Gamma quirk: several array fields (`outcomes`, `clobTokenIds`, `outcomePrices`)
arrive as JSON-*encoded strings*, not JSON arrays — e.g. the literal string
'["Yes", "No"]'. `_parse_market` decodes them defensively so the rest of the bot
sees clean `Market`/`Outcome` objects. That decoding is pure and covered by the
self-test with no network.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

import httpx

from polybot.models import Market, Outcome


logger = logging.getLogger(__name__)


def _as_list(value) -> list:
    """Gamma sends some arrays as JSON-encoded strings. Normalize to a real list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _as_decimal(value, default: str = "0") -> Decimal:
    try:
        return Decimal(str(value)) if value is not None else Decimal(default)
    except (InvalidOperation, ValueError):
        return Decimal(default)


def _parse_datetime(value) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        # Gamma uses ISO-8601, usually with a trailing Z.
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class GammaClient:
    """Fetches and parses markets from the Gamma API."""

    def __init__(self, base_url: str, timeout_s: float = 15.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_s

    # -------- pure parsing (network-free, unit-tested) --------

    @staticmethod
    def _parse_market(raw: dict) -> Market | None:
        """
        Build a Market from one Gamma market record. Returns None if the record
        lacks the token ids / outcomes needed to actually trade it.
        """
        names = _as_list(raw.get("outcomes"))
        token_ids = _as_list(raw.get("clobTokenIds"))
        prices = _as_list(raw.get("outcomePrices"))

        if not names or not token_ids or len(names) != len(token_ids):
            return None

        outcomes: list[Outcome] = []
        for i, (name, tok) in enumerate(zip(names, token_ids)):
            last = None
            if i < len(prices):
                last = _as_decimal(prices[i], default="0")
            outcomes.append(Outcome(name=str(name), token_id=str(tok), last_price=last))

        condition_id = str(raw.get("conditionId") or raw.get("id") or "")
        if not condition_id:
            return None

        return Market(
            condition_id=condition_id,
            question=str(raw.get("question") or raw.get("title") or "(unknown)"),
            slug=str(raw.get("slug") or ""),
            outcomes=outcomes,
            end_date=_parse_datetime(raw.get("endDate")),
            closed=bool(raw.get("closed", False)),
            liquidity_usd=_as_decimal(raw.get("liquidity")),
            volume_usd=_as_decimal(raw.get("volume")),
        )

    # -------- network --------

    def fetch_active_markets(self, limit: int = 100) -> list[Market]:
        """
        Pull active (open, accepting orders) markets, most-liquid first.

        Raises httpx.HTTPError on network/HTTP failure — callers decide whether to
        degrade gracefully (the scan/paper CLIs catch and report it).
        """
        params = {
            "closed": "false",
            "active": "true",
            "limit": str(limit),
            "order": "liquidity",
            "ascending": "false",
        }
        url = f"{self._base_url}/markets"
        logger.info(f"Gamma: GET {url} (limit={limit})")
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        records = data if isinstance(data, list) else data.get("data", [])
        markets: list[Market] = []
        for rec in records:
            m = self._parse_market(rec)
            if m is not None and not m.closed:
                markets.append(m)
        logger.info(f"Gamma: parsed {len(markets)} tradeable markets from {len(records)} records")
        return markets


# ============================================================
# Self-test (network-free — exercises the parser)
# ============================================================


if __name__ == "__main__":
    """
    Verify Gamma's JSON-encoded-string fields decode into clean Markets:
        python3 -m polybot.clients.gamma
    """
    import sys

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    print("Test 1: parse a well-formed binary market (string-encoded arrays)")
    raw = {
        "conditionId": "0xcondition123",
        "question": "Will the Fed cut rates in July?",
        "slug": "fed-cut-july",
        "outcomes": '["Yes", "No"]',
        "clobTokenIds": '["11111", "22222"]',
        "outcomePrices": '["0.62", "0.38"]',
        "endDate": "2026-07-31T00:00:00Z",
        "closed": False,
        "liquidity": "125000.5",
        "volume": "980000",
    }
    m = GammaClient._parse_market(raw)
    expect("market parsed", m is not None)
    expect("is binary", m.is_binary)
    expect("question preserved", m.question.startswith("Will the Fed"))
    expect("yes token id", m.outcomes[0].token_id == "11111")
    expect("no token id", m.outcomes[1].token_id == "22222")
    expect("yes last price 0.62", m.outcomes[0].last_price == Decimal("0.62"))
    expect("liquidity decimal", m.liquidity_usd == Decimal("125000.5"))
    expect("end date parsed (tz-aware)",
           m.end_date is not None and m.end_date.tzinfo is not None)
    print()

    print("Test 2: already-list arrays also work")
    raw2 = dict(raw)
    raw2["outcomes"] = ["Yes", "No"]
    raw2["clobTokenIds"] = ["aaa", "bbb"]
    m2 = GammaClient._parse_market(raw2)
    expect("parsed with real lists", m2 is not None and m2.token_ids == ["aaa", "bbb"])
    print()

    print("Test 3: malformed / incomplete records are rejected (return None)")
    expect("missing token ids -> None",
           GammaClient._parse_market({"conditionId": "x", "outcomes": '["Yes","No"]'}) is None)
    expect("mismatched lengths -> None",
           GammaClient._parse_market({
               "conditionId": "x",
               "outcomes": '["Yes","No"]',
               "clobTokenIds": '["only-one"]',
           }) is None)
    expect("garbage json string -> None",
           GammaClient._parse_market({
               "conditionId": "x",
               "outcomes": "not-json",
               "clobTokenIds": "also-not-json",
           }) is None)
    print()

    print("Test 4: multi-outcome (categorical) market parses all legs")
    raw3 = {
        "conditionId": "0xmulti",
        "question": "Who wins?",
        "outcomes": '["A", "B", "C"]',
        "clobTokenIds": '["1", "2", "3"]',
    }
    m3 = GammaClient._parse_market(raw3)
    expect("3 outcomes parsed", m3 is not None and len(m3.outcomes) == 3)
    expect("not flagged binary", not m3.is_binary)
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
