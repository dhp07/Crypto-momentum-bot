"""
Pytest coverage for polybot's core decision path.

These are focused assertions on the highest-value invariants — the arbitrage
math, the risk gate's vetoes, and the broker's settlement — so `pytest` exercises
polybot alongside the crypto bot. Each polybot module also carries a richer
`python3 -m polybot.<module>` self-test; `test_all_module_selftests_pass` runs
them all so nothing is missed.
"""

from __future__ import annotations

import subprocess
import sys
from decimal import Decimal

import pytest

from polybot.config import ArbitrageConfig, load_config
from polybot.execution import PaperBroker
from polybot.models import BookLevel, Leg, Market, OrderBook, Outcome, TradePlan
from polybot.risk import ApprovedPlan, RejectReason, RiskGate, RiskParams, RiskState
from polybot.strategy.arbitrage import ComplementArbitrageStrategy
from polybot.strategy.base import MarketContext

D = Decimal


# ------------------------------------------------------------
# Arbitrage strategy
# ------------------------------------------------------------


def _binary_market() -> Market:
    return Market(
        condition_id="0xmarket",
        question="Will it rain?",
        slug="rain",
        outcomes=[Outcome("Yes", "yes"), Outcome("No", "no")],
    )


def _ctx(ask_yes, ask_no, size="100") -> MarketContext:
    books = {
        "yes": OrderBook("yes", bids=[], asks=[BookLevel(D(str(ask_yes)), D(size))]),
        "no": OrderBook("no", bids=[], asks=[BookLevel(D(str(ask_no)), D(size))]),
    }
    return MarketContext(_binary_market(), books)


@pytest.fixture
def arb_strategy() -> ComplementArbitrageStrategy:
    cfg = ArbitrageConfig(enabled=True, min_edge=0.015, fee_buffer=0.005, min_leg_depth_shares=50)
    return ComplementArbitrageStrategy(cfg)


def test_arbitrage_fires_on_genuine_edge(arb_strategy):
    plans = arb_strategy.evaluate(_ctx("0.48", "0.49"))
    assert len(plans) == 1
    plan = plans[0]
    assert plan.kind == "arbitrage"
    assert plan.cost == D("0.97")
    assert plan.edge_per_share == D("0.025")  # 0.03 raw - 0.005 buffer


def test_arbitrage_ignores_fair_market(arb_strategy):
    assert arb_strategy.evaluate(_ctx("0.50", "0.50")) == []


def test_arbitrage_ignores_thin_leg(arb_strategy):
    assert arb_strategy.evaluate(_ctx("0.48", "0.49", size="10")) == []


# ------------------------------------------------------------
# Risk gate
# ------------------------------------------------------------


def _arb_plan(market_id="0xm") -> TradePlan:
    return TradePlan(
        market_id=market_id, question="q", strategy="complement_arb", kind="arbitrage",
        legs=[Leg("yes", "Yes", "BUY", D("0.48"), D("1")),
              Leg("no", "No", "BUY", D("0.49"), D("1"))],
        edge_per_share=D("0.025"), reason="t",
    )


def _params() -> RiskParams:
    return RiskParams(
        bankroll_fraction=D("0.05"), max_concurrent_positions=5,
        min_order_usd=D("10"), max_order_usd=D("200"),
        daily_loss_kill_switch_pct=D("0.10"), max_total_exposure_pct=D("0.60"),
        consecutive_loss_limit=5, fee_pct=D("0"),
    )


def _state(**over) -> RiskState:
    base = dict(bankroll=D("1000"), free_cash=D("1000"), open_markets={},
                realized_pnl_today=D("0"), consecutive_losses=0)
    base.update(over)
    return RiskState(**base)


def test_gate_sizes_to_bankroll_fraction():
    d = RiskGate(_params()).evaluate(_arb_plan(), _state())
    assert d.approved
    assert abs(d.approved_plan.notional_usd - D("50")) < D("1e-9")
    legs = d.approved_plan.plan.legs
    assert legs[0].shares == legs[1].shares  # arbitrage stays hedged


def test_gate_kill_switch():
    d = RiskGate(_params()).evaluate(_arb_plan(), _state(realized_pnl_today=D("-100")))
    assert not d.approved and d.reject_reason == RejectReason.KILL_SWITCH


def test_gate_max_exposure():
    d = RiskGate(_params()).evaluate(
        _arb_plan("0xnew"),
        _state(free_cash=D("400"), open_markets={"a": D("300"), "b": D("300")}),
    )
    assert not d.approved and d.reject_reason == RejectReason.MAX_EXPOSURE


def test_gate_caps_at_max_order():
    d = RiskGate(_params()).evaluate(_arb_plan(), _state(bankroll=D("10000"), free_cash=D("10000")))
    assert d.approved and d.approved_plan.notional_usd == D("200")


# ------------------------------------------------------------
# Broker settlement — the arbitrage invariant
# ------------------------------------------------------------


def _approved_arb(shares="100") -> ApprovedPlan:
    plan = TradePlan(
        market_id="0xarb", question="q", strategy="complement_arb", kind="arbitrage",
        legs=[Leg("yes", "Yes", "BUY", D("0.48"), D(shares)),
              Leg("no", "No", "BUY", D("0.49"), D(shares))],
        edge_per_share=D("0.03"), reason="t",
    )
    return ApprovedPlan(plan=plan, notional_usd=plan.cost, binding_constraint="t", est_entry_fee=D("0"))


@pytest.mark.parametrize("winner", ["yes", "no"])
def test_arbitrage_profit_is_outcome_independent(winner):
    broker = PaperBroker(D("1000"), slippage_cents=D("0"), fee_bps=D("0"))
    broker.open(_approved_arb("100"), None)
    pnl = broker.settle_resolution("0xarb", {winner})
    assert pnl == D("3")  # 100 * (1 - 0.97), whichever side wins


def test_directional_loss_is_possible():
    plan = TradePlan(
        market_id="0xdir", question="q", strategy="momentum", kind="directional",
        legs=[Leg("yes", "Yes", "BUY", D("0.50"), D("100"))],
        edge_per_share=D("0.1"), reason="t",
    )
    ap = ApprovedPlan(plan=plan, notional_usd=plan.cost, binding_constraint="t", est_entry_fee=D("0"))
    broker = PaperBroker(D("1000"), D("0"), D("0"))
    broker.open(ap, None)
    assert broker.settle_resolution("0xdir", {"no"}) == D("-50")


# ------------------------------------------------------------
# Config + full offline self-test suite
# ------------------------------------------------------------


def test_config_loads():
    cfg = load_config()
    assert cfg.strategy.arbitrage.enabled
    assert 0 < cfg.sizing.bankroll_fraction <= 0.25


@pytest.mark.parametrize("module", [
    "polybot.models",
    "polybot.config",
    "polybot.clients.gamma",
    "polybot.clients.clob",
    "polybot.strategy.arbitrage",
    "polybot.strategy.momentum",
    "polybot.risk",
    "polybot.execution",
    "polybot.engine",
])
def test_all_module_selftests_pass(module):
    result = subprocess.run([sys.executable, "-m", module], capture_output=True, text=True)
    assert result.returncode == 0, f"{module} self-test failed:\n{result.stdout}\n{result.stderr}"
