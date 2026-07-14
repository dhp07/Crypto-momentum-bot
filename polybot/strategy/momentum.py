"""
Directional momentum — the prediction-market cousin of the crypto bot's breakout.

Where the crypto bot buys a price breaking above its recent high, this buys an
*outcome whose implied probability is trending up*. If a market's YES mid has
climbed from 0.40 to 0.48 over the last several snapshots, momentum says the
market is repricing toward YES and there may be more to go.

Unlike arbitrage, this is a genuine directional bet — it can lose. Two guards keep
it sane, both bounded by the fact that price *is* probability here:

  - `max_entry_price`: don't chase a token already near $1. Upside is only
    `1 - price`, so a 0.90 token has at most 10 cents of room and asymmetric
    downside.
  - `min_entry_price`: don't buy longshots near $0 — thin, noisy, and dominated
    by resolution risk.

It needs a short history of mid prices, which the engine maintains per token
across scan cycles. With too few snapshots it simply stays flat. Off by default
in params.yaml until validated on paper.
"""

from __future__ import annotations

import logging
from decimal import Decimal

from polybot.config import MomentumConfig
from polybot.models import Leg, TradePlan
from polybot.strategy.base import MarketContext, Strategy


logger = logging.getLogger(__name__)


class MomentumStrategy(Strategy):
    """Buys an outcome whose mid price has risen by at least `min_move` recently."""

    def __init__(self, config: MomentumConfig) -> None:
        super().__init__("momentum")
        self._lookback = config.lookback_snapshots
        self._min_move = Decimal(str(config.min_move))
        self._max_entry = Decimal(str(config.max_entry_price))
        self._min_entry = Decimal(str(config.min_entry_price))

    def evaluate(self, ctx: MarketContext) -> list[TradePlan]:
        market = ctx.market
        plans: list[TradePlan] = []

        for outcome in market.outcomes:
            mids = ctx.mids(outcome.token_id)
            if len(mids) < self._lookback:
                continue  # not enough history yet

            window = mids[-self._lookback:]
            move = window[-1] - window[0]
            if move < self._min_move:
                continue  # not trending up enough

            book = ctx.book(outcome.token_id)
            if book is None or book.best_ask is None or not book.asks:
                continue  # nothing to buy

            entry = book.asks[0].price
            if entry > self._max_entry:
                logger.debug(
                    f"{self.name}: {outcome.name} entry {entry} > max {self._max_entry}; skip"
                )
                continue
            if entry < self._min_entry:
                logger.debug(
                    f"{self.name}: {outcome.name} entry {entry} < min {self._min_entry}; skip"
                )
                continue

            reason = (
                f"{outcome.name} mid {window[0]} -> {window[-1]} "
                f"(+{move} over {self._lookback}); enter at ask {entry}"
            )
            logger.info(f"MOMENTUM {market.condition_id[:10]}… {reason}")
            plans.append(
                TradePlan(
                    market_id=market.condition_id,
                    question=market.question,
                    strategy=self.name,
                    kind="directional",
                    legs=[
                        Leg(
                            token_id=outcome.token_id,
                            outcome_name=outcome.name,
                            side="BUY",
                            limit_price=entry,
                            shares=Decimal("1"),  # template; risk gate scales
                        )
                    ],
                    edge_per_share=move,  # trend strength, an expectation not a promise
                    reason=reason,
                )
            )

        return plans


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify momentum entry logic and its price guards:
        python3 -m polybot.strategy.momentum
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

    cfg = MomentumConfig(
        enabled=True, lookback_snapshots=6, min_move=0.05,
        max_entry_price=0.85, min_entry_price=0.15,
    )
    strat = MomentumStrategy(cfg)

    market = Market(
        condition_id="0xmom", question="Will X happen?", slug="x",
        outcomes=[Outcome("Yes", "yes"), Outcome("No", "no")],
    )

    def ctx(hist_yes, ask_yes) -> MarketContext:
        books = {
            "yes": OrderBook("yes", bids=[], asks=[BookLevel(D(str(ask_yes)), D("100"))]),
            "no": OrderBook("no", bids=[], asks=[BookLevel(D("0.5"), D("100"))]),
        }
        return MarketContext(market, books, history={"yes": [D(str(x)) for x in hist_yes]})

    # --- Test 1: clear uptrend, entry in range -> fires ---
    print("Test 1: YES mid 0.40->0.50 over 6 snapshots, ask 0.50 -> fires")
    plans = strat.evaluate(ctx([0.40, 0.42, 0.44, 0.46, 0.48, 0.50], 0.50))
    yes_plans = [p for p in plans if p.legs[0].outcome_name == "Yes"]
    expect("a YES plan fired", len(yes_plans) == 1)
    if yes_plans:
        expect("directional", yes_plans[0].kind == "directional")
        expect("single leg BUY at 0.50", yes_plans[0].legs[0].limit_price == D("0.50"))
        expect("edge == move 0.10", yes_plans[0].edge_per_share == D("0.10"))
    print()

    # --- Test 2: not enough history ---
    print("Test 2: only 3 snapshots (< lookback 6) -> no plan")
    expect("no plan", strat.evaluate(ctx([0.40, 0.45, 0.50], 0.50)) == [])
    print()

    # --- Test 3: move too small ---
    print("Test 3: 0.48 -> 0.50 (+0.02 < 0.05) -> no plan")
    expect("no plan", strat.evaluate(ctx([0.48, 0.48, 0.49, 0.49, 0.50, 0.50], 0.50)) == [])
    print()

    # --- Test 4: entry too expensive (near $1) ---
    print("Test 4: strong uptrend but ask 0.90 > max 0.85 -> skip")
    expect("no plan (too pricey)",
           strat.evaluate(ctx([0.78, 0.80, 0.83, 0.86, 0.88, 0.90], 0.90)) == [])
    print()

    # --- Test 5: entry too cheap (longshot) ---
    print("Test 5: uptrend but ask 0.12 < min 0.15 -> skip")
    expect("no plan (longshot)",
           strat.evaluate(ctx([0.04, 0.05, 0.07, 0.09, 0.11, 0.12], 0.12)) == [])
    print()

    # --- Test 6: downtrend never buys ---
    print("Test 6: falling mid 0.50 -> 0.40 -> no plan")
    expect("no plan (downtrend)",
           strat.evaluate(ctx([0.50, 0.48, 0.46, 0.44, 0.42, 0.40], 0.40)) == [])
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
