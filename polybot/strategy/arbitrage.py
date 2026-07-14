"""
Complement arbitrage — the flagship, risk-free Polymarket strategy.

The idea in one line: **exactly one outcome of a market pays $1, so a full set of
outcomes is worth exactly $1 — if you can buy the set for less, the difference is
locked profit.**

For a binary market that means one YES share + one NO share. Whichever way the
market resolves, that pair pays $1. So if the best ask on YES plus the best ask on
NO sums to, say, $0.97, buying both costs $0.97 and redeems for $1.00 at
resolution — a guaranteed $0.03 per pair, independent of the outcome. The same
holds for a categorical market: buy one share of every outcome; total ask below
$1 is free money.

This generalizes cleanly, so the strategy handles any number of outcomes. It only
acts when, after subtracting a fee/slippage buffer, the locked edge clears the
configured minimum AND every leg has enough depth to actually fill the set.

The edge is only "risk-free" under the usual caveats — both legs must fill, the
market must resolve validly, and you tolerate capital lockup until resolution.
The fee_buffer exists to keep marginal, illusory edges from being taken.
"""

from __future__ import annotations

import logging
from decimal import Decimal

from polybot.config import ArbitrageConfig
from polybot.models import Leg, TradePlan
from polybot.strategy.base import MarketContext, Strategy


logger = logging.getLogger(__name__)


class ComplementArbitrageStrategy(Strategy):
    """Buys a full outcome set whenever it can be assembled for under $1."""

    def __init__(self, config: ArbitrageConfig) -> None:
        super().__init__("complement_arb")
        self._min_edge = Decimal(str(config.min_edge))
        self._fee_buffer = Decimal(str(config.fee_buffer))
        self._min_depth = Decimal(str(config.min_leg_depth_shares))

    def evaluate(self, ctx: MarketContext) -> list[TradePlan]:
        market = ctx.market

        # Need a buyable ask on EVERY outcome to assemble a complete set.
        legs: list[Leg] = []
        total_ask = Decimal("0")
        for outcome in market.outcomes:
            book = ctx.book(outcome.token_id)
            if book is None or book.best_ask is None or not book.asks:
                return []  # can't complete the set — no arb
            top = book.asks[0]
            if top.size < self._min_depth:
                logger.debug(
                    f"{self.name} {market.condition_id[:10]}…: leg {outcome.name} "
                    f"depth {top.size} < min {self._min_depth}; skip"
                )
                return []
            total_ask += top.price
            legs.append(
                Leg(
                    token_id=outcome.token_id,
                    outcome_name=outcome.name,
                    side="BUY",
                    limit_price=top.price,
                    shares=Decimal("1"),  # template; risk gate scales the whole set
                )
            )

        raw_edge = Decimal("1") - total_ask          # profit per set before costs
        net_edge = raw_edge - self._fee_buffer       # after modeled fees/slippage

        if net_edge < self._min_edge:
            return []

        reason = (
            f"outcome asks sum to {total_ask} (<$1); locked edge {raw_edge} "
            f"-> {net_edge} net of {self._fee_buffer} buffer"
        )
        logger.info(
            f"ARB {market.condition_id[:10]}… {market.question[:48]!r}: {reason}"
        )
        return [
            TradePlan(
                market_id=market.condition_id,
                question=market.question,
                strategy=self.name,
                kind="arbitrage",
                legs=legs,
                edge_per_share=net_edge,
                reason=reason,
            )
        ]


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify the arbitrage math — fires only on genuine, deep-enough edges:
        python3 -m polybot.strategy.arbitrage
    """
    import sys

    from polybot.models import BookLevel, Market, OrderBook, Outcome

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    D = Decimal

    cfg = ArbitrageConfig(
        enabled=True, min_edge=0.015, fee_buffer=0.005, min_leg_depth_shares=50
    )
    strat = ComplementArbitrageStrategy(cfg)

    def binary_market() -> Market:
        return Market(
            condition_id="0xmarket_abcdef",
            question="Will it rain?",
            slug="rain",
            outcomes=[Outcome("Yes", "yes_tok"), Outcome("No", "no_tok")],
        )

    def ctx_with_asks(ask_yes, size_yes, ask_no, size_no) -> MarketContext:
        books = {
            "yes_tok": OrderBook("yes_tok", bids=[], asks=[BookLevel(D(str(ask_yes)), D(str(size_yes)))]),
            "no_tok": OrderBook("no_tok", bids=[], asks=[BookLevel(D(str(ask_no)), D(str(size_no)))]),
        }
        return MarketContext(market=binary_market(), books=books)

    # --- Test 1: clear arbitrage (0.48 + 0.49 = 0.97) ---
    print("Test 1: asks 0.48 + 0.49 = 0.97 -> fires, net edge 0.025")
    plans = strat.evaluate(ctx_with_asks("0.48", 100, "0.49", 100))
    expect("one plan emitted", len(plans) == 1)
    if plans:
        p = plans[0]
        expect("two legs", len(p.legs) == 2)
        expect("both legs BUY", all(l.side == "BUY" for l in p.legs))
        expect("cost of 1 set == 0.97", p.cost == D("0.97"))
        # raw edge 0.03, minus 0.005 buffer = 0.025
        expect("net edge == 0.025", p.edge_per_share == D("0.025"))
        expect("kind is arbitrage", p.kind == "arbitrage")
    print()

    # --- Test 2: no edge (asks sum to exactly 1.00) ---
    print("Test 2: asks 0.50 + 0.50 = 1.00 -> no arb")
    expect("no plan", strat.evaluate(ctx_with_asks("0.50", 100, "0.50", 100)) == [])
    print()

    # --- Test 3: overpriced set (sum > 1) ---
    print("Test 3: asks 0.55 + 0.52 = 1.07 -> no arb")
    expect("no plan", strat.evaluate(ctx_with_asks("0.55", 100, "0.52", 100)) == [])
    print()

    # --- Test 4: edge exists but below min_edge after buffer ---
    print("Test 4: asks 0.49 + 0.50 = 0.99 -> raw 0.01, net 0.005 < min 0.015 -> skip")
    expect("no plan (below min_edge)", strat.evaluate(ctx_with_asks("0.49", 100, "0.50", 100)) == [])
    print()

    # --- Test 5: good edge but a leg is too thin ---
    print("Test 5: 0.48 + 0.49 edge but NO leg depth 10 < 50 -> skip")
    expect("no plan (thin leg)", strat.evaluate(ctx_with_asks("0.48", 100, "0.49", 10)) == [])
    print()

    # --- Test 6: a missing book on one leg means no complete set ---
    print("Test 6: one leg has no asks -> cannot assemble set -> skip")
    books = {
        "yes_tok": OrderBook("yes_tok", bids=[], asks=[BookLevel(D("0.40"), D("100"))]),
        "no_tok": OrderBook("no_tok", bids=[], asks=[]),
    }
    expect("no plan", strat.evaluate(MarketContext(binary_market(), books)) == [])
    print()

    # --- Test 7: categorical (3-outcome) arbitrage ---
    print("Test 7: 3 outcomes 0.30+0.30+0.30 = 0.90 -> fires, 3-leg set")
    m3 = Market(
        condition_id="0xmulti", question="Who wins?", slug="who",
        outcomes=[Outcome("A", "a"), Outcome("B", "b"), Outcome("C", "c")],
    )
    books3 = {
        "a": OrderBook("a", bids=[], asks=[BookLevel(D("0.30"), D("100"))]),
        "b": OrderBook("b", bids=[], asks=[BookLevel(D("0.30"), D("100"))]),
        "c": OrderBook("c", bids=[], asks=[BookLevel(D("0.30"), D("100"))]),
    }
    plans3 = strat.evaluate(MarketContext(m3, books3))
    expect("one plan", len(plans3) == 1)
    expect("three legs", plans3 and len(plans3[0].legs) == 3)
    expect("set cost 0.90", plans3 and plans3[0].cost == D("0.90"))
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
