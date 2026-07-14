"""
Strategy interface — the abstract base every prediction-market strategy implements.

Like the crypto bot's `Strategy`, a strategy here is narrow and pure: given a
market, its live order books, and a short history of mid prices, it returns zero
or more `TradePlan`s. It does NOT size positions, check bankroll, or place orders
— those are the risk gate's and broker's jobs downstream. Keeping strategies
ignorant of money is what lets us unit-test their logic in isolation.

A `MarketContext` bundles the per-market data a strategy might need:
  - `books`: token_id -> current OrderBook (from the CLOB)
  - `history`: token_id -> recent mid prices, oldest first (maintained by the engine)

Arbitrage uses only `books`; momentum uses `history`. Both receive the same
context so the engine can run any mix of strategies over one snapshot.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal

from polybot.models import Market, OrderBook, TradePlan


@dataclass(frozen=True)
class MarketContext:
    """Everything a strategy may read about one market at decision time."""

    market: Market
    books: dict[str, OrderBook]
    history: dict[str, list[Decimal]] = field(default_factory=dict)

    def book(self, token_id: str) -> OrderBook | None:
        return self.books.get(token_id)

    def mids(self, token_id: str) -> list[Decimal]:
        return self.history.get(token_id, [])


class Strategy(ABC):
    """Abstract base for all strategies. Subclasses implement evaluate()."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def evaluate(self, ctx: MarketContext) -> list[TradePlan]:
        """
        Inspect one market's context and return any trade plans it warrants.

        Returns an empty list when there is nothing to do — the common case.
        Plans carry TEMPLATE sizes (typically 1 share/pair); the risk gate scales
        them to dollars.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<Strategy {self.name!r}>"
