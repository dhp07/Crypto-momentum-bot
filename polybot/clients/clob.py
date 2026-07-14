"""
CLOB client — reads live order books from Polymarket's CLOB API.

The CLOB (https://clob.polymarket.com) is the matching engine. For our purposes
it answers one question per outcome token: "what can I buy or sell right now, and
in what size?" That is the `/book` endpoint, which returns resting bids and asks.

Reads are public and unauthenticated. Order *placement* is authenticated and
signed — deliberately out of scope for this data/paper build; see execution.py
for where a LiveBroker would slot in.

Book normalization is pure and unit-tested offline: bids are sorted best (highest)
first, asks best (lowest) first, and non-numeric levels are dropped, so strategies
can trust `best_bid`/`best_ask`/`mid` without re-checking the wire format.
"""

from __future__ import annotations

import logging
from decimal import Decimal, InvalidOperation

import httpx

from polybot.models import BookLevel, OrderBook


logger = logging.getLogger(__name__)


def _level(raw: dict) -> BookLevel | None:
    try:
        price = Decimal(str(raw["price"]))
        size = Decimal(str(raw["size"]))
    except (KeyError, InvalidOperation, ValueError, TypeError):
        return None
    if price <= 0 or size <= 0:
        return None
    return BookLevel(price=price, size=size)


class ClobClient:
    """Fetches and normalizes order books from the CLOB."""

    def __init__(self, base_url: str, timeout_s: float = 15.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_s

    # -------- pure parsing (network-free, unit-tested) --------

    @staticmethod
    def _parse_book(token_id: str, raw: dict) -> OrderBook:
        """
        Normalize a raw CLOB /book payload into an OrderBook with bids sorted
        highest-first and asks sorted lowest-first. Bad levels are dropped.
        """
        bids = [lvl for lvl in (_level(b) for b in raw.get("bids", [])) if lvl]
        asks = [lvl for lvl in (_level(a) for a in raw.get("asks", [])) if lvl]
        bids.sort(key=lambda l: l.price, reverse=True)  # best bid = highest
        asks.sort(key=lambda l: l.price)                # best ask = lowest
        return OrderBook(token_id=token_id, bids=bids, asks=asks)

    # -------- network --------

    def get_book(self, token_id: str) -> OrderBook:
        """Fetch one token's order book. Raises httpx.HTTPError on failure."""
        url = f"{self._base_url}/book"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.get(url, params={"token_id": token_id})
            resp.raise_for_status()
            raw = resp.json()
        return self._parse_book(token_id, raw)

    def get_books(self, token_ids: list[str]) -> dict[str, OrderBook]:
        """
        Fetch several books, reusing one HTTP connection. A single token failing
        is logged and skipped rather than aborting the whole batch.
        """
        books: dict[str, OrderBook] = {}
        url = f"{self._base_url}/book"
        with httpx.Client(timeout=self._timeout) as client:
            for tok in token_ids:
                try:
                    resp = client.get(url, params={"token_id": tok})
                    resp.raise_for_status()
                    books[tok] = self._parse_book(tok, resp.json())
                except httpx.HTTPError as e:
                    logger.warning(f"CLOB: book fetch failed for {tok}: {e}")
        return books


# ============================================================
# Self-test (network-free — exercises book normalization)
# ============================================================


if __name__ == "__main__":
    """
    Verify book parsing: sorting, mid, and dropping of junk levels:
        python3 -m polybot.clients.clob
    """
    import sys

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    D = Decimal

    print("Test 1: unsorted wire levels normalize to best-first")
    raw = {
        "bids": [
            {"price": "0.58", "size": "200"},
            {"price": "0.60", "size": "100"},   # true best bid, arrives second
            {"price": "0.59", "size": "150"},
        ],
        "asks": [
            {"price": "0.63", "size": "300"},
            {"price": "0.62", "size": "150"},   # true best ask, arrives second
        ],
    }
    book = ClobClient._parse_book("tok", raw)
    expect("best_bid == 0.60", book.best_bid == D("0.60"))
    expect("best_ask == 0.62", book.best_ask == D("0.62"))
    expect("bids sorted descending", [l.price for l in book.bids] == [D("0.60"), D("0.59"), D("0.58")])
    expect("asks sorted ascending", [l.price for l in book.asks] == [D("0.62"), D("0.63")])
    expect("mid == 0.61", book.mid == D("0.61"))
    print()

    print("Test 2: malformed / non-positive levels are dropped")
    raw2 = {
        "bids": [
            {"price": "0.50", "size": "100"},
            {"price": "0.00", "size": "100"},     # zero price -> drop
            {"price": "abc", "size": "100"},       # non-numeric -> drop
            {"price": "0.49"},                      # missing size -> drop
        ],
        "asks": [
            {"price": "0.55", "size": "0"},        # zero size -> drop
            {"price": "0.56", "size": "40"},       # keep
        ],
    }
    book2 = ClobClient._parse_book("tok", raw2)
    expect("only one valid bid kept", len(book2.bids) == 1 and book2.best_bid == D("0.50"))
    expect("only one valid ask kept", len(book2.asks) == 1 and book2.best_ask == D("0.56"))
    print()

    print("Test 3: empty book has no crossable prices")
    empty = ClobClient._parse_book("tok", {})
    expect("no best_bid", empty.best_bid is None)
    expect("no best_ask", empty.best_ask is None)
    expect("mid is None", empty.mid is None)
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
