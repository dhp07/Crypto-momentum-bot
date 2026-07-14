"""
Engine — the orchestrator that wires every component into one loop.

This is where the isolated pieces finally run together:

    market + books -> strategies -> risk gate -> broker -> (later) settlement

The engine is driven ONE MARKET SNAPSHOT AT A TIME via `process_market()`. It is
source-agnostic: the `scan`/`paper` CLIs feed it live snapshots from the Gamma +
CLOB clients; tests feed it synthetic ones. Same engine, different source.

Per snapshot the engine:
  1. updates a rolling per-token mid-price history (so momentum has a trend to read),
  2. runs every enabled strategy over the market's `MarketContext`,
  3. sorts the resulting plans best-edge-first,
  4. sizes each through the risk gate against the broker's real state, and
  5. opens approved plans on the broker.

Settlement is separate: when a market resolves, `settle()` books the P&L and
updates the consecutive-loss / daily-P&L bookkeeping that feeds the circuit
breakers — the same day-roll discipline as the crypto engine, so a losing streak
pauses new entries for the day and releases at the next day boundary rather than
latching forever.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from polybot.config import PolyConfig
from polybot.execution import PaperBroker
from polybot.models import Market, OrderBook
from polybot.risk import RiskGate, RiskState
from polybot.strategy.base import MarketContext, Strategy


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineAction:
    """What the engine did with one plan on one snapshot."""

    action: str          # "opened" | "rejected" | "no_cash_refused"
    strategy: str
    market_id: str
    detail: str = ""


class PolyEngine:
    """Orchestrates strategies, risk, and the broker over market snapshots."""

    def __init__(
        self,
        config: PolyConfig,
        strategies: list[Strategy],
        risk_gate: RiskGate,
        broker: PaperBroker,
        bankroll: Decimal,
    ) -> None:
        self._config = config
        self._strategies = strategies
        self._gate = risk_gate
        self._broker = broker
        self._bankroll = bankroll

        # Rolling mid history per token, sized for the momentum lookback (+cushion).
        self._hist_len = config.strategy.momentum.lookback_snapshots + 10
        self._history: dict[str, deque[Decimal]] = {}

        # Risk bookkeeping (mirrors the crypto engine's day-roll discipline).
        self._consecutive_losses = 0
        self._current_day: date | None = None
        self._realized_at_day_start = Decimal("0")

        logger.info(
            f"PolyEngine ready: {len(strategies)} strateg"
            f"{'y' if len(strategies) == 1 else 'ies'} "
            f"({', '.join(s.name for s in strategies)}), bankroll ${bankroll}, "
            f"history_len={self._hist_len}"
        )

    # -------- internal --------

    def _update_history(self, market: Market, books: dict[str, OrderBook]) -> dict[str, list[Decimal]]:
        """Append each token's current mid to its rolling history; return the histories."""
        out: dict[str, list[Decimal]] = {}
        for token_id in market.token_ids:
            book = books.get(token_id)
            if book is not None and book.mid is not None:
                dq = self._history.setdefault(token_id, deque(maxlen=self._hist_len))
                dq.append(book.mid)
            out[token_id] = list(self._history.get(token_id, []))
        return out

    def _roll_day_if_needed(self, now: datetime | None) -> None:
        day = now.date() if now is not None else None
        if day != self._current_day:
            if self._current_day is not None and self._consecutive_losses > 0:
                logger.debug(
                    f"Day rolled {self._current_day} -> {day}; "
                    f"consecutive_losses reset from {self._consecutive_losses}"
                )
            self._current_day = day
            self._realized_at_day_start = self._broker.realized_pnl
            self._consecutive_losses = 0

    def _risk_state(self) -> RiskState:
        return RiskState(
            bankroll=self._bankroll,
            free_cash=self._broker.cash,
            open_markets=self._broker.deployed,
            realized_pnl_today=self._broker.realized_pnl - self._realized_at_day_start,
            consecutive_losses=self._consecutive_losses,
        )

    # -------- the loop body --------

    def process_market(
        self,
        market: Market,
        books: dict[str, OrderBook],
        now: datetime | None = None,
    ) -> list[EngineAction]:
        """Evaluate one market snapshot end-to-end. Returns what happened per plan."""
        self._roll_day_if_needed(now)
        history = self._update_history(market, books)
        ctx = MarketContext(market=market, books=books, history=history)

        # Gather plans from every strategy, best-edge first.
        plans = []
        for strat in self._strategies:
            plans.extend(strat.evaluate(ctx))
        plans.sort(key=lambda p: p.edge_per_share, reverse=True)

        actions: list[EngineAction] = []
        for plan in plans:
            if self._config.logging.log_all_plans:
                logger.info(
                    f"PLAN [{plan.strategy}] {plan.market_id[:10]}…: {plan.reason}"
                )
            decision = self._gate.evaluate(plan, self._risk_state())
            if not decision.approved:
                actions.append(EngineAction(
                    "rejected", plan.strategy, plan.market_id,
                    detail=str(decision.reject_reason.value if decision.reject_reason else ""),
                ))
                continue
            pos = self._broker.open(decision.approved_plan, now)
            if pos is None:
                actions.append(EngineAction(
                    "no_cash_refused", plan.strategy, plan.market_id))
                continue
            actions.append(EngineAction(
                "opened", plan.strategy, plan.market_id,
                detail=f"${decision.approved_plan.notional_usd:.2f}"))
        return actions

    # -------- settlement --------

    def settle(
        self,
        market_id: str,
        winning_token_ids: set[str],
        now: datetime | None = None,
    ) -> Decimal:
        """Resolve a held market, book the P&L, and update the loss counter."""
        self._roll_day_if_needed(now)
        pnl = self._broker.settle_resolution(market_id, winning_token_ids, now)
        if pnl < 0:
            self._consecutive_losses += 1
        elif pnl > 0:
            self._consecutive_losses = 0
        logger.info(
            f"Settled {market_id[:10]}…: P&L ${pnl:.4f}, "
            f"consecutive_losses now {self._consecutive_losses}"
        )
        return pnl

    # -------- monitoring --------

    def status(self, mids: dict[str, Decimal] | None = None) -> dict:
        marks = mids or {}
        return {
            "cash": self._broker.cash,
            "equity": self._broker.equity(marks),
            "open_positions": list(self._broker.positions.keys()),
            "num_open": len(self._broker.positions),
            "realized_pnl": self._broker.realized_pnl,
            "consecutive_losses": self._consecutive_losses,
            "num_fills": len(self._broker.fills),
        }


# ============================================================
# Self-test — full-pipeline integration
# ============================================================


if __name__ == "__main__":
    """
    Drive the whole chain with synthetic snapshots and verify an arbitrage is
    found, sized, opened, and settled into a risk-free profit:
        python3 -m polybot.engine
    """
    import sys
    from datetime import timezone

    from polybot.config import load_config
    from polybot.models import BookLevel, Market, OrderBook, Outcome
    from polybot.risk import RiskGate, RiskParams
    from polybot.strategy.arbitrage import ComplementArbitrageStrategy
    from polybot.strategy.momentum import MomentumStrategy

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    D = Decimal
    cfg = load_config()

    def fresh_engine(bankroll="1000"):
        broker = PaperBroker(D(bankroll), slippage_cents=D("0"), fee_bps=D("0"))
        gate = RiskGate(RiskParams.from_config(cfg))
        strategies = [
            ComplementArbitrageStrategy(cfg.strategy.arbitrage),
            MomentumStrategy(cfg.strategy.momentum),
        ]
        return PolyEngine(cfg, strategies, gate, broker, D(bankroll)), broker

    def market() -> Market:
        return Market(
            condition_id="0xrain_market_01",
            question="Will it rain in NYC tomorrow?",
            slug="rain-nyc",
            outcomes=[Outcome("Yes", "yes_tok"), Outcome("No", "no_tok")],
        )

    def arb_books(ask_yes, ask_no, size="500") -> dict[str, OrderBook]:
        return {
            "yes_tok": OrderBook("yes_tok",
                                 bids=[BookLevel(D("0.40"), D(size))],
                                 asks=[BookLevel(D(str(ask_yes)), D(size))]),
            "no_tok": OrderBook("no_tok",
                                bids=[BookLevel(D("0.45"), D(size))],
                                asks=[BookLevel(D(str(ask_no)), D(size))]),
        }

    t0 = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)

    # --- Scenario A: arbitrage found -> opened -> settled to profit ---
    print("Scenario A: arb 0.47 + 0.50 = 0.97 -> open, then resolve YES")
    engine, broker = fresh_engine()
    actions = engine.process_market(market(), arb_books("0.47", "0.50"), now=t0)
    opened = [a for a in actions if a.action == "opened"]
    expect("exactly one plan opened", len(opened) == 1)
    expect("it was the arb strategy", opened and opened[0].strategy == "complement_arb")
    expect("position is open on the market", "0xrain_market_01" in broker.positions)
    # Sized to 5% of 1000 = $50 at set cost 0.97 -> ~51.546 shares each leg
    pos = broker.positions["0xrain_market_01"]
    expect("legs balanced (hedged)", pos.shares_of("yes_tok") == pos.shares_of("no_tok"))

    pnl = engine.settle("0xrain_market_01", {"yes_tok"}, now=t0)
    expect("settled to a PROFIT (arb is risk-free)", pnl > 0)
    expect("position cleared after settle", "0xrain_market_01" not in broker.positions)
    expect("consecutive_losses still 0", engine._consecutive_losses == 0)
    print(f"    (arb P&L was ${pnl:.4f} on a $50 stake)")
    print()

    # --- Scenario B: no arb (asks sum to >= 1) -> nothing opens ---
    print("Scenario B: asks 0.52 + 0.50 = 1.02 -> no opportunity")
    engine, broker = fresh_engine()
    actions = engine.process_market(market(), arb_books("0.52", "0.50"), now=t0)
    expect("no plans opened", all(a.action != "opened" for a in actions))
    expect("no positions", len(broker.positions) == 0)
    print()

    # --- Scenario C: already-held market is not re-entered ---
    print("Scenario C: same market seen twice -> second snapshot rejected ALREADY_HELD")
    engine, broker = fresh_engine()
    engine.process_market(market(), arb_books("0.47", "0.50"), now=t0)
    actions2 = engine.process_market(market(), arb_books("0.47", "0.50"), now=t0)
    rejected = [a for a in actions2 if a.action == "rejected"]
    expect("second pass rejected", len(rejected) == 1)
    expect("reason ALREADY_HELD", rejected and "already_open" in rejected[0].detail)
    print()

    # --- Scenario D: status snapshot is coherent ---
    print("Scenario D: status snapshot")
    st = engine.status()
    expect("status has equity", "equity" in st)
    expect("one open position", st["num_open"] == 1)
    print(f"    status: {st}")
    print()

    # --- Scenario E: a losing directional settle bumps the loss counter ---
    print("Scenario E: momentum entry that resolves wrong -> consecutive_losses += 1")
    # Enable momentum in a copied config and feed a rising history.
    cfg_mom = load_config()
    object.__setattr__(cfg_mom.strategy.momentum, "enabled", True)
    broker = PaperBroker(D("1000"), D("0"), D("0"))
    gate = RiskGate(RiskParams.from_config(cfg_mom))
    engine = PolyEngine(
        cfg_mom,
        [MomentumStrategy(cfg_mom.strategy.momentum)],
        gate, broker, D("1000"),
    )
    m2 = Market(condition_id="0xmom_market", question="Will Y happen?", slug="y",
                outcomes=[Outcome("Yes", "y_yes"), Outcome("No", "y_no")])
    # Feed rising YES mids across enough snapshots to trip momentum.
    lookback = cfg_mom.strategy.momentum.lookback_snapshots
    opened_mom = False
    for i in range(lookback + 2):
        mid = D("0.40") + D("0.02") * i
        ask = mid + D("0.005")
        books = {
            "y_yes": OrderBook("y_yes", bids=[BookLevel(mid - D("0.005"), D("500"))],
                               asks=[BookLevel(ask, D("500"))]),
            "y_no": OrderBook("y_no", bids=[BookLevel(D("0.5"), D("500"))],
                              asks=[BookLevel(D("0.6"), D("500"))]),
        }
        acts = engine.process_market(m2, books, now=t0)
        if any(a.action == "opened" for a in acts):
            opened_mom = True
            break
    expect("momentum eventually opened on the uptrend", opened_mom)
    if opened_mom:
        pnl = engine.settle("0xmom_market", {"y_no"}, now=t0)  # YES holder loses
        expect("directional loss booked (< 0)", pnl < 0)
        expect("consecutive_losses incremented to 1", engine._consecutive_losses == 1)
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
