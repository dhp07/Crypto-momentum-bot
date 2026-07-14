"""
Domain models — the vocabulary the whole bot speaks.

Polymarket is a prediction market. You do not buy an asset; you buy a *share of
an outcome*. A binary market ("Will X happen by date D?") has two outcome
tokens — YES and NO — each priced between $0 and $1. That price is the market's
implied probability. At resolution the winning token pays exactly $1 per share
and the losing token pays $0.

Two consequences drive everything downstream:

  1. Price is bounded. A YES token can never be worth more than $1, so upside is
     always `1 - price` and downside is always `price`. Sizing and edge math are
     done in these terms, not in unbounded percentage moves.

  2. YES and NO are complements. Exactly one pays out, so in a frictionless
     market `price(YES) + price(NO) == 1`. When the two best asks sum to *less*
     than 1, buying both locks a risk-free profit — the arbitrage the bot hunts.

These types are plain, immutable data. Nothing here touches the network or money;
the clients build them from API JSON and the strategies read them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal


# ------------------------------------------------------------
# Order book
# ------------------------------------------------------------


@dataclass(frozen=True)
class BookLevel:
    """One price level in an order book: a price and the size resting there."""

    price: Decimal   # dollars per share, in (0, 1)
    size: Decimal    # number of shares available at this price


@dataclass(frozen=True)
class OrderBook:
    """
    A snapshot of one outcome token's order book.

    `bids` are people willing to BUY from you (you sell into the highest bid).
    `asks` are people willing to SELL to you (you buy from the lowest ask).
    Both are stored best-first: bids descending, asks ascending.
    """

    token_id: str
    bids: list[BookLevel] = field(default_factory=list)
    asks: list[BookLevel] = field(default_factory=list)
    timestamp: datetime | None = None

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> Decimal | None:
        """Midpoint of the top of book, or whichever side exists alone."""
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            return (bb + ba) / Decimal("2")
        return bb if bb is not None else ba

    @property
    def spread(self) -> Decimal | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return ba - bb

    def depth_for(self, side: str) -> Decimal:
        """Total shares resting on the side you'd take when BUYING/SELLING."""
        levels = self.asks if side.upper() == "BUY" else self.bids
        return sum((lvl.size for lvl in levels), Decimal("0"))


# ------------------------------------------------------------
# Markets and outcomes
# ------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """One side of a market — e.g. the YES token — with its own tradeable token id."""

    name: str            # "Yes", "No", or a candidate name in a multi-outcome market
    token_id: str        # the CLOB token id used to fetch books and place orders
    last_price: Decimal | None = None  # last trade / quoted price from the markets API


@dataclass(frozen=True)
class Market:
    """
    A tradeable Polymarket market and its outcome tokens.

    `condition_id` is the on-chain identifier; `slug`/`question` are human labels.
    `outcomes` are the token legs — two for a binary market, more for a
    categorical one. `liquidity` and `volume` are USD figures from the markets
    API, used only to filter the universe down to markets worth trading.
    """

    condition_id: str
    question: str
    slug: str
    outcomes: list[Outcome]
    end_date: datetime | None = None
    closed: bool = False
    liquidity_usd: Decimal = Decimal("0")
    volume_usd: Decimal = Decimal("0")

    @property
    def is_binary(self) -> bool:
        return len(self.outcomes) == 2

    @property
    def token_ids(self) -> list[str]:
        return [o.token_id for o in self.outcomes]

    def outcome_by_token(self, token_id: str) -> Outcome | None:
        for o in self.outcomes:
            if o.token_id == token_id:
                return o
        return None

    def __repr__(self) -> str:  # keep logs readable — the question can be long
        q = self.question if len(self.question) <= 60 else self.question[:57] + "..."
        return f"<Market {self.condition_id[:10]}… {q!r} outcomes={len(self.outcomes)}>"


# ------------------------------------------------------------
# Trade plans — a strategy's proposed action
# ------------------------------------------------------------


@dataclass(frozen=True)
class Leg:
    """
    One order within a trade plan: buy (or sell) `shares` of one outcome token
    at `limit_price`. Arbitrage plans carry two legs; directional plans, one.

    `shares` on a plan coming out of a strategy is a TEMPLATE quantity (usually
    1). The risk gate scales every leg by a common factor to hit the target
    dollar size, which keeps an arbitrage's two legs share-for-share balanced.
    """

    token_id: str
    outcome_name: str
    side: str            # "BUY" or "SELL"
    limit_price: Decimal
    shares: Decimal

    @property
    def notional(self) -> Decimal:
        return self.limit_price * self.shares

    def scaled(self, factor: Decimal) -> "Leg":
        return Leg(
            token_id=self.token_id,
            outcome_name=self.outcome_name,
            side=self.side,
            limit_price=self.limit_price,
            shares=self.shares * factor,
        )


@dataclass(frozen=True)
class TradePlan:
    """
    A strategy's complete, self-contained proposal — the analogue of the crypto
    bot's Signal, but able to carry multiple legs so a two-sided arbitrage is one
    atomic unit.

    `edge_per_share` is the strategy's estimate of expected profit per unit of the
    plan's template size, net of the fee buffer it accounted for. For arbitrage
    it is a guaranteed number (1 - cost of the pair); for directional trades it is
    an expectation, not a promise. The risk gate reads it only for logging.
    """

    market_id: str
    question: str
    strategy: str
    kind: str                 # "arbitrage" | "directional"
    legs: list[Leg]
    edge_per_share: Decimal
    reason: str

    @property
    def cost(self) -> Decimal:
        """Cash needed to open every BUY leg (SELL legs return cash, netted here)."""
        total = Decimal("0")
        for leg in self.legs:
            if leg.side.upper() == "BUY":
                total += leg.notional
            else:
                total -= leg.notional
        return total

    def scaled(self, factor: Decimal) -> "TradePlan":
        return TradePlan(
            market_id=self.market_id,
            question=self.question,
            strategy=self.strategy,
            kind=self.kind,
            legs=[leg.scaled(factor) for leg in self.legs],
            edge_per_share=self.edge_per_share,
            reason=self.reason,
        )


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify the model math — book aggregation, complement pricing, plan cost/scaling:
        python3 -m polybot.models
    """
    import sys

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    D = Decimal

    print("Test 1: OrderBook best/mid/spread/depth")
    book = OrderBook(
        token_id="tok_yes",
        bids=[BookLevel(D("0.60"), D("100")), BookLevel(D("0.59"), D("200"))],
        asks=[BookLevel(D("0.62"), D("150")), BookLevel(D("0.63"), D("300"))],
    )
    expect("best_bid == 0.60", book.best_bid == D("0.60"))
    expect("best_ask == 0.62", book.best_ask == D("0.62"))
    expect("mid == 0.61", book.mid == D("0.61"))
    expect("spread == 0.02", book.spread == D("0.02"))
    expect("buy depth == 450 (asks)", book.depth_for("BUY") == D("450"))
    expect("sell depth == 300 (bids)", book.depth_for("SELL") == D("300"))
    print()

    print("Test 2: one-sided book falls back to the side that exists")
    only_bid = OrderBook("t", bids=[BookLevel(D("0.4"), D("10"))], asks=[])
    expect("mid falls back to best_bid", only_bid.mid == D("0.4"))
    expect("spread is None with one side", only_bid.spread is None)
    print()

    print("Test 3: Market shape helpers")
    m = Market(
        condition_id="0xabcdef1234",
        question="Will it rain tomorrow?",
        slug="rain-tomorrow",
        outcomes=[Outcome("Yes", "tok_yes"), Outcome("No", "tok_no")],
    )
    expect("is_binary", m.is_binary)
    expect("token_ids", m.token_ids == ["tok_yes", "tok_no"])
    expect("outcome_by_token finds No", m.outcome_by_token("tok_no").name == "No")
    expect("outcome_by_token misses unknown", m.outcome_by_token("nope") is None)
    print()

    print("Test 4: TradePlan cost and scaling (complement arbitrage @ 0.48 + 0.49)")
    plan = TradePlan(
        market_id="0xabcdef1234",
        question="Will it rain tomorrow?",
        strategy="complement_arb",
        kind="arbitrage",
        legs=[
            Leg("tok_yes", "Yes", "BUY", D("0.48"), D("1")),
            Leg("tok_no", "No", "BUY", D("0.49"), D("1")),
        ],
        edge_per_share=D("0.03"),
        reason="asks sum to 0.97 < 1",
    )
    expect("cost of 1-share pair == 0.97", plan.cost == D("0.97"))
    scaled = plan.scaled(D("100"))
    expect("scaled cost == 97", scaled.cost == D("97"))
    expect("both legs scaled to 100 shares",
           all(leg.shares == D("100") for leg in scaled.legs))
    expect("edge unchanged by scaling", scaled.edge_per_share == D("0.03"))
    print()

    print("Test 5: mixed BUY/SELL plan nets cash correctly")
    swap = TradePlan(
        market_id="m", question="q", strategy="s", kind="directional",
        legs=[
            Leg("a", "Yes", "BUY", D("0.70"), D("10")),   # costs 7
            Leg("b", "No", "SELL", D("0.20"), D("10")),   # returns 2
        ],
        edge_per_share=D("0"), reason="test",
    )
    expect("net cost == 7 - 2 == 5", swap.cost == D("5"))
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
