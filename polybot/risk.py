"""
Risk gate — the mandatory checkpoint between a strategy's plan and the broker.

Every `TradePlan` passes through here. The gate either approves it as a
dollar-sized `ApprovedPlan` or rejects it with a reason. Nothing reaches the
broker without clearing this layer — it is the safety core of the bot.

Sizing model: FIXED FRACTION of bankroll. Each opened plan targets
`bankroll_fraction * bankroll` dollars (e.g. $50 on a $1,000 roll), clamped to
[min_order, max_order], to free cash, and to the remaining exposure budget. The
gate then scales the plan's template legs by `target / plan.cost` so an
arbitrage's legs stay share-for-share balanced.

The gate is pure: it reads a `RiskState` snapshot rather than tracking state
itself, which keeps it deterministic and trivial to test. In the live bot that
state is assembled from the broker; in tests it's passed directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from polybot.models import TradePlan


logger = logging.getLogger(__name__)


class RejectReason(str, Enum):
    KILL_SWITCH = "daily_kill_switch_tripped"
    LOSS_PAUSE = "consecutive_loss_pause_active"
    ALREADY_HELD = "position_already_open_for_market"
    MAX_POSITIONS = "max_concurrent_positions_reached"
    MAX_EXPOSURE = "total_exposure_cap_reached"
    INSUFFICIENT_BALANCE = "insufficient_free_cash"
    BELOW_MIN_SIZE = "sized_below_minimum_order"
    DEGENERATE_PLAN = "plan_has_nonpositive_cost"


@dataclass(frozen=True)
class RiskState:
    """Snapshot of everything the gate needs. The gate reads, never mutates."""

    bankroll: Decimal                     # sizing + kill-switch reference
    free_cash: Decimal                    # cash not tied up in open plans
    open_markets: dict[str, Decimal]      # market_id -> cost currently deployed
    realized_pnl_today: Decimal           # today's settled P&L (negative = loss)
    consecutive_losses: int

    @property
    def num_open(self) -> int:
        return len(self.open_markets)

    @property
    def current_exposure(self) -> Decimal:
        return sum(self.open_markets.values(), Decimal("0"))


@dataclass(frozen=True)
class RiskParams:
    bankroll_fraction: Decimal
    max_concurrent_positions: int
    min_order_usd: Decimal
    max_order_usd: Decimal
    daily_loss_kill_switch_pct: Decimal
    max_total_exposure_pct: Decimal
    consecutive_loss_limit: int
    fee_pct: Decimal

    @classmethod
    def from_config(cls, config) -> "RiskParams":
        return cls(
            bankroll_fraction=Decimal(str(config.sizing.bankroll_fraction)),
            max_concurrent_positions=config.sizing.max_concurrent_positions,
            min_order_usd=Decimal(str(config.sizing.min_order_usd)),
            max_order_usd=Decimal(str(config.sizing.max_order_usd)),
            daily_loss_kill_switch_pct=Decimal(str(config.risk.daily_loss_kill_switch)),
            max_total_exposure_pct=Decimal(str(config.risk.max_total_exposure)),
            consecutive_loss_limit=config.risk.consecutive_loss_limit,
            fee_pct=Decimal(str(config.execution.fee_bps)) / Decimal("10000"),
        )


@dataclass(frozen=True)
class ApprovedPlan:
    """A plan that cleared the gate, scaled to a concrete dollar size."""

    plan: TradePlan             # already scaled to the sized shares
    notional_usd: Decimal       # cash the broker will deploy (= scaled plan.cost)
    binding_constraint: str     # which limit set the size, for transparency
    est_entry_fee: Decimal      # modeled fee on the opening buys (logged)


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    approved_plan: ApprovedPlan | None = None
    reject_reason: RejectReason | None = None
    detail: str = ""


class RiskGate:
    """The mandatory risk checkpoint. Construct with params; call evaluate per plan."""

    def __init__(self, params: RiskParams) -> None:
        self._p = params
        logger.info(
            f"RiskGate: fraction={params.bankroll_fraction}, "
            f"max_positions={params.max_concurrent_positions}, "
            f"order=[${params.min_order_usd},${params.max_order_usd}], "
            f"kill={params.daily_loss_kill_switch_pct}, "
            f"max_exposure={params.max_total_exposure_pct}, "
            f"loss_limit={params.consecutive_loss_limit}"
        )

    def evaluate(self, plan: TradePlan, state: RiskState) -> RiskDecision:
        mid = plan.market_id[:10]

        # --- Circuit breaker 1: daily kill switch ---
        kill_threshold = -(self._p.daily_loss_kill_switch_pct * state.bankroll)
        if state.realized_pnl_today <= kill_threshold:
            detail = (
                f"daily P&L {state.realized_pnl_today} <= kill threshold {kill_threshold} "
                f"({self._p.daily_loss_kill_switch_pct:.0%} of {state.bankroll})"
            )
            logger.warning(f"REJECT {mid}…: KILL_SWITCH — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.KILL_SWITCH, detail=detail)

        # --- Circuit breaker 2: consecutive-loss pause ---
        if state.consecutive_losses >= self._p.consecutive_loss_limit:
            detail = f"{state.consecutive_losses} losses >= limit {self._p.consecutive_loss_limit}"
            logger.warning(f"REJECT {mid}…: LOSS_PAUSE — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.LOSS_PAUSE, detail=detail)

        # --- Position check 1: already in this market ---
        if plan.market_id in state.open_markets:
            detail = f"already holding market {mid}… (${state.open_markets[plan.market_id]})"
            logger.info(f"REJECT {mid}…: ALREADY_HELD — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.ALREADY_HELD, detail=detail)

        # --- Position check 2: max concurrent positions ---
        if state.num_open >= self._p.max_concurrent_positions:
            detail = f"{state.num_open} open >= max {self._p.max_concurrent_positions}"
            logger.info(f"REJECT {mid}…: MAX_POSITIONS — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.MAX_POSITIONS, detail=detail)

        # --- Guard: a plan must actually cost money to open ---
        if plan.cost <= 0:
            detail = f"plan cost {plan.cost} <= 0"
            logger.warning(f"REJECT {mid}…: DEGENERATE_PLAN — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.DEGENERATE_PLAN, detail=detail)

        # --- Exposure budget remaining ---
        exposure_cap = self._p.max_total_exposure_pct * state.bankroll
        remaining_budget = exposure_cap - state.current_exposure
        if remaining_budget <= 0:
            detail = (
                f"exposure {state.current_exposure} >= cap {exposure_cap} "
                f"({self._p.max_total_exposure_pct:.0%} of {state.bankroll})"
            )
            logger.info(f"REJECT {mid}…: MAX_EXPOSURE — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.MAX_EXPOSURE, detail=detail)

        # --- Sizing ---
        target = self._p.bankroll_fraction * state.bankroll
        target = min(target, self._p.max_order_usd)      # cap per-plan
        available = min(state.free_cash, remaining_budget)

        if state.free_cash < self._p.min_order_usd:
            detail = f"free cash {state.free_cash} < min order {self._p.min_order_usd}"
            logger.info(f"REJECT {mid}…: INSUFFICIENT_BALANCE — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.INSUFFICIENT_BALANCE, detail=detail)

        if target <= available:
            notional = target
            # target = min(fraction*bankroll, max_order); which one bound it?
            binding = "max_order" if target >= self._p.max_order_usd else "bankroll_fraction"
        else:
            notional = available
            binding = "free_cash" if state.free_cash < remaining_budget else "exposure_cap"

        if notional < self._p.min_order_usd:
            detail = (
                f"sized notional {notional} < min order {self._p.min_order_usd} "
                f"(binding: {binding})"
            )
            logger.info(f"REJECT {mid}…: BELOW_MIN_SIZE — {detail}")
            return RiskDecision(False, reject_reason=RejectReason.BELOW_MIN_SIZE, detail=detail)

        # --- Approve: scale the template plan to the sized notional ---
        factor = notional / plan.cost
        sized = plan.scaled(factor)
        # Recompute exact deployed cost after scaling (== notional up to Decimal precision)
        deployed = sized.cost
        est_fee = sum(
            (leg.notional for leg in sized.legs if leg.side.upper() == "BUY"),
            Decimal("0"),
        ) * self._p.fee_pct

        approved = ApprovedPlan(
            plan=sized,
            notional_usd=deployed,
            binding_constraint=binding,
            est_entry_fee=est_fee,
        )
        logger.info(
            f"APPROVE {mid}… [{plan.strategy}]: notional=${deployed:.2f} "
            f"(binding: {binding}; {self._p.bankroll_fraction:.0%} of ${state.bankroll} "
            f"target ${self._p.bankroll_fraction * state.bankroll:.2f}); "
            f"scale x{factor:.4f}; est entry fee ${est_fee:.4f}"
        )
        return RiskDecision(True, approved_plan=approved)


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify every veto fires and sizing is exact:
        python3 -m polybot.risk
    """
    import sys

    from polybot.models import Leg, TradePlan

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    D = Decimal

    params = RiskParams(
        bankroll_fraction=D("0.05"),
        max_concurrent_positions=5,
        min_order_usd=D("10"),
        max_order_usd=D("200"),
        daily_loss_kill_switch_pct=D("0.10"),
        max_total_exposure_pct=D("0.60"),
        consecutive_loss_limit=5,
        fee_pct=D("0"),
    )
    gate = RiskGate(params)

    def arb_plan(market_id: str = "0xmarket01") -> TradePlan:
        # A 1-set costs 0.97 (0.48 + 0.49)
        return TradePlan(
            market_id=market_id, question="q", strategy="complement_arb", kind="arbitrage",
            legs=[
                Leg("yes", "Yes", "BUY", D("0.48"), D("1")),
                Leg("no", "No", "BUY", D("0.49"), D("1")),
            ],
            edge_per_share=D("0.025"), reason="test arb",
        )

    def clean_state(**overrides) -> RiskState:
        base = dict(
            bankroll=D("1000"), free_cash=D("1000"),
            open_markets={}, realized_pnl_today=D("0"), consecutive_losses=0,
        )
        base.update(overrides)
        return RiskState(**base)

    print("Testing RiskGate ($1,000 bankroll, 5% fraction = $50 target)\n")

    # --- Test 1: clean approve, sized to 5% = $50 ---
    print("Test 1: clean arb -> approved, notional $50, legs balanced")
    d = gate.evaluate(arb_plan(), clean_state())
    expect("approved", d.approved)
    if d.approved_plan:
        ap = d.approved_plan
        expect("notional == $50", abs(ap.notional_usd - D("50")) < D("0.0000001"))
        expect("binding == bankroll_fraction", ap.binding_constraint == "bankroll_fraction")
        # 50 / 0.97 ≈ 51.546 shares on each leg, equal
        s0, s1 = ap.plan.legs[0].shares, ap.plan.legs[1].shares
        expect("legs share-balanced (arb stays hedged)", s0 == s1)
        expect("shares ≈ 51.546", abs(s0 - (D("50") / D("0.97"))) < D("0.0001"))
    print()

    # --- Test 2: kill switch ---
    print("Test 2: down $100 today (>= 10% kill) -> rejected")
    d = gate.evaluate(arb_plan(), clean_state(realized_pnl_today=D("-100")))
    expect("rejected", not d.approved)
    expect("reason KILL_SWITCH", d.reject_reason == RejectReason.KILL_SWITCH)
    print()

    # --- Test 3: consecutive-loss pause ---
    print("Test 3: 5 consecutive losses -> rejected")
    d = gate.evaluate(arb_plan(), clean_state(consecutive_losses=5))
    expect("rejected", not d.approved)
    expect("reason LOSS_PAUSE", d.reject_reason == RejectReason.LOSS_PAUSE)
    print()

    # --- Test 4: already holding this market ---
    print("Test 4: already holding the market -> rejected")
    d = gate.evaluate(arb_plan("0xmarket01"), clean_state(open_markets={"0xmarket01": D("50")}))
    expect("rejected", not d.approved)
    expect("reason ALREADY_HELD", d.reject_reason == RejectReason.ALREADY_HELD)
    print()

    # --- Test 5: max concurrent positions ---
    print("Test 5: 5 positions already open -> rejected")
    d = gate.evaluate(
        arb_plan("0xnew"),
        clean_state(open_markets={f"0xm{i}": D("50") for i in range(5)}),
    )
    expect("rejected", not d.approved)
    expect("reason MAX_POSITIONS", d.reject_reason == RejectReason.MAX_POSITIONS)
    print()

    # --- Test 6: exposure cap reached ---
    print("Test 6: $600 already deployed (== 60% cap) -> rejected")
    d = gate.evaluate(
        arb_plan("0xnew"),
        clean_state(free_cash=D("400"), open_markets={"0xa": D("300"), "0xb": D("300")}),
    )
    expect("rejected", not d.approved)
    expect("reason MAX_EXPOSURE", d.reject_reason == RejectReason.MAX_EXPOSURE)
    print()

    # --- Test 7: free cash binds below the 5% target ---
    print("Test 7: only $30 free -> approved at $30, free_cash-bound")
    d = gate.evaluate(arb_plan(), clean_state(free_cash=D("30")))
    expect("approved", d.approved)
    if d.approved_plan:
        expect("notional == $30", abs(d.approved_plan.notional_usd - D("30")) < D("0.0000001"))
        expect("binding == free_cash", d.approved_plan.binding_constraint == "free_cash")
    print()

    # --- Test 8: below-minimum after clamping ---
    print("Test 8: only $5 free (< $10 min) -> rejected INSUFFICIENT_BALANCE")
    d = gate.evaluate(arb_plan(), clean_state(free_cash=D("5")))
    expect("rejected", not d.approved)
    expect("reason INSUFFICIENT_BALANCE", d.reject_reason == RejectReason.INSUFFICIENT_BALANCE)
    print()

    # --- Test 9: max_order cap binds on a big bankroll ---
    print("Test 9: $10,000 bankroll -> 5% = $500 capped to $200 max_order")
    d = gate.evaluate(arb_plan(), clean_state(bankroll=D("10000"), free_cash=D("10000")))
    expect("approved", d.approved)
    if d.approved_plan:
        expect("notional capped at $200", d.approved_plan.notional_usd == D("200"))
        expect("binding == max_order", d.approved_plan.binding_constraint == "max_order")
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
