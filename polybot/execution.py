"""
Execution — turns approved plans into fills and tracks the virtual account.

The `PaperBroker` SIMULATES trading against live Polymarket books: it takes an
`ApprovedPlan` from the risk gate, applies modeled slippage (fills are a touch
worse than the quoted limit) and any fee, and updates a virtual cash balance and
set of open positions. No wallet, no signed orders, no real money.

Prediction-market positions settle in one of two ways, both supported here:

  - `settle_resolution(...)` — the market resolves. The winning outcome's shares
    pay $1 each; every other outcome pays $0. This is how arbitrage and
    held-to-expiry directional trades realize P&L.
  - `close_position(...)` — sell out early into the current book (e.g. a
    momentum exit), receiving the quoted price per share.

`mark_to_market(...)` values open positions at live mids for an equity readout
between those events.

A future `LiveBroker` would implement the same surface — open / close / settle —
by signing EIP-712 CLOB orders instead of simulating fills. The engine wouldn't
change. All money is `Decimal`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from polybot.risk import ApprovedPlan


logger = logging.getLogger(__name__)


def _clamp_price(p: Decimal) -> Decimal:
    """Outcome-token prices live in (0, 1]. Keep simulated fills inside that."""
    if p < Decimal("0.001"):
        return Decimal("0.001")
    if p > Decimal("1"):
        return Decimal("1")
    return p


@dataclass(frozen=True)
class HeldLeg:
    """One filled leg inside an open position."""

    token_id: str
    outcome_name: str
    shares: Decimal
    fill_price: Decimal   # actual price paid per share, after slippage


@dataclass(frozen=True)
class Fill:
    """A completed (simulated) execution, for the trade blotter."""

    market_id: str
    token_id: str
    side: str            # "BUY" | "SELL"
    price: Decimal
    shares: Decimal
    fee: Decimal
    timestamp: datetime | None


@dataclass
class PaperPosition:
    """An open position — one filled trade plan. Held until settled or closed."""

    market_id: str
    question: str
    strategy: str
    kind: str                       # "arbitrage" | "directional"
    legs: list[HeldLeg]
    entry_cost: Decimal             # total cash out at open (fills + entry fee)
    opened_at: datetime | None = None

    def shares_of(self, token_id: str) -> Decimal:
        return sum((l.shares for l in self.legs if l.token_id == token_id), Decimal("0"))

    def market_value(self, mids: dict[str, Decimal]) -> Decimal:
        """Mark open legs to the given mid prices (unpriced legs held at fill)."""
        total = Decimal("0")
        for leg in self.legs:
            price = mids.get(leg.token_id, leg.fill_price)
            total += leg.shares * price
        return total


class Broker(ABC):
    """Interface every broker implements. Paper now; live later, same signatures."""

    @abstractmethod
    def open(self, approved: ApprovedPlan, fill_time: datetime | None) -> PaperPosition | None:
        raise NotImplementedError

    @abstractmethod
    def settle_resolution(
        self, market_id: str, winning_token_ids: set[str], when: datetime | None
    ) -> Decimal:
        raise NotImplementedError


class PaperBroker(Broker):
    """Simulated broker with a virtual USDC account."""

    def __init__(
        self,
        starting_cash: Decimal,
        slippage_cents: Decimal,
        fee_bps: Decimal,
    ) -> None:
        self.cash = starting_cash
        self.starting_cash = starting_cash
        self._slippage = slippage_cents            # dollars/share added on the cross
        self._fee_pct = fee_bps / Decimal("10000")
        self.positions: dict[str, PaperPosition] = {}
        self.realized_pnl = Decimal("0")
        self.fills: list[Fill] = []
        logger.info(
            f"PaperBroker: cash=${starting_cash} slippage=${slippage_cents}/share "
            f"fee={self._fee_pct}"
        )

    # -------- monitoring --------

    def equity(self, mids: dict[str, Decimal]) -> Decimal:
        held = sum((pos.market_value(mids) for pos in self.positions.values()), Decimal("0"))
        return self.cash + held

    @property
    def deployed(self) -> dict[str, Decimal]:
        """market_id -> entry cost currently at work (for the risk gate's exposure)."""
        return {mid: pos.entry_cost for mid, pos in self.positions.items()}

    # -------- open --------

    def open(self, approved: ApprovedPlan, fill_time: datetime | None) -> PaperPosition | None:
        plan = approved.plan
        if plan.market_id in self.positions:
            logger.warning(f"open: already holding {plan.market_id[:10]}…; refusing")
            return None

        held: list[HeldLeg] = []
        gross = Decimal("0")
        for leg in plan.legs:
            # Buying crosses the spread upward; selling downward.
            if leg.side.upper() == "BUY":
                fill = _clamp_price(leg.limit_price + self._slippage)
            else:
                fill = _clamp_price(leg.limit_price - self._slippage)
            gross += fill * leg.shares
            held.append(HeldLeg(leg.token_id, leg.outcome_name, leg.shares, fill))

        fee = gross * self._fee_pct
        total_cost = gross + fee
        if total_cost > self.cash:
            logger.warning(
                f"open {plan.market_id[:10]}…: cost ${total_cost} > cash ${self.cash}; skip"
            )
            return None

        self.cash -= total_cost
        for leg, hl in zip(plan.legs, held):
            self.fills.append(
                Fill(plan.market_id, hl.token_id, "BUY", hl.fill_price, hl.shares,
                     Decimal("0"), fill_time)
            )

        pos = PaperPosition(
            market_id=plan.market_id,
            question=plan.question,
            strategy=plan.strategy,
            kind=plan.kind,
            legs=held,
            entry_cost=total_cost,
            opened_at=fill_time,
        )
        self.positions[plan.market_id] = pos
        logger.info(
            f"OPEN {plan.market_id[:10]}… [{plan.strategy}]: {len(held)} legs, "
            f"cost ${total_cost:.4f} (fee ${fee:.4f}), cash now ${self.cash:.2f}"
        )
        return pos

    # -------- settle at resolution --------

    def settle_resolution(
        self, market_id: str, winning_token_ids: set[str], when: datetime | None = None
    ) -> Decimal:
        """
        Resolve a held market: winning shares pay $1, losing shares pay $0.
        Returns the trade's realized P&L and removes the position.
        """
        pos = self.positions.get(market_id)
        if pos is None:
            logger.warning(f"settle: no open position for {market_id[:10]}…")
            return Decimal("0")

        proceeds = Decimal("0")
        for leg in pos.legs:
            payout = Decimal("1") if leg.token_id in winning_token_ids else Decimal("0")
            proceeds += leg.shares * payout
            self.fills.append(
                Fill(market_id, leg.token_id, "SETTLE", payout, leg.shares, Decimal("0"), when)
            )

        self.cash += proceeds
        pnl = proceeds - pos.entry_cost
        self.realized_pnl += pnl
        del self.positions[market_id]
        logger.info(
            f"SETTLE {market_id[:10]}… [{pos.strategy}]: proceeds ${proceeds:.4f} "
            f"- cost ${pos.entry_cost:.4f} = P&L ${pnl:.4f}; cash now ${self.cash:.2f}"
        )
        return pnl

    # -------- close early into the book --------

    def close_position(
        self, market_id: str, sell_prices: dict[str, Decimal], when: datetime | None = None
    ) -> Decimal:
        """
        Sell every leg out at the given per-token prices (typically current bids),
        with slippage against us. Returns realized P&L and removes the position.
        """
        pos = self.positions.get(market_id)
        if pos is None:
            logger.warning(f"close: no open position for {market_id[:10]}…")
            return Decimal("0")

        gross = Decimal("0")
        for leg in pos.legs:
            quote = sell_prices.get(leg.token_id, leg.fill_price)
            fill = _clamp_price(quote - self._slippage)
            gross += leg.shares * fill
            self.fills.append(
                Fill(market_id, leg.token_id, "SELL", fill, leg.shares, Decimal("0"), when)
            )
        fee = gross * self._fee_pct
        net = gross - fee
        self.cash += net
        pnl = net - pos.entry_cost
        self.realized_pnl += pnl
        del self.positions[market_id]
        logger.info(
            f"CLOSE {market_id[:10]}… [{pos.strategy}]: net ${net:.4f} "
            f"- cost ${pos.entry_cost:.4f} = P&L ${pnl:.4f}; cash now ${self.cash:.2f}"
        )
        return pnl


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify fills, slippage, the risk-free arb property, and directional settle:
        python3 -m polybot.execution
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

    def approved_arb(shares="100") -> ApprovedPlan:
        plan = TradePlan(
            market_id="0xarb", question="Will it rain?", strategy="complement_arb",
            kind="arbitrage",
            legs=[
                Leg("yes", "Yes", "BUY", D("0.48"), D(shares)),
                Leg("no", "No", "BUY", D("0.49"), D(shares)),
            ],
            edge_per_share=D("0.03"), reason="arb",
        )
        return ApprovedPlan(plan=plan, notional_usd=plan.cost, binding_constraint="test",
                            est_entry_fee=D("0"))

    # --- Test 1: open deducts cost (no slippage/fee) ---
    print("Test 1: open 100-share arb set @ 0.48+0.49 = $97 cost")
    b = PaperBroker(D("1000"), slippage_cents=D("0"), fee_bps=D("0"))
    pos = b.open(approved_arb("100"), None)
    expect("position opened", pos is not None)
    expect("cash 1000 -> 903", b.cash == D("903"))
    expect("entry_cost == 97", pos.entry_cost == D("97"))
    expect("holds 100 YES + 100 NO", pos.shares_of("yes") == D("100") and pos.shares_of("no") == D("100"))
    print()

    # --- Test 2: arb pays the SAME profit whichever way it resolves ---
    print("Test 2: arb is outcome-independent — +$3 if YES, +$3 if NO")
    b1 = PaperBroker(D("1000"), D("0"), D("0"))
    b1.open(approved_arb("100"), None)
    pnl_yes = b1.settle_resolution("0xarb", {"yes"})
    expect("YES resolution P&L == +3", pnl_yes == D("3"))
    expect("cash back to 1003", b1.cash == D("1003"))

    b2 = PaperBroker(D("1000"), D("0"), D("0"))
    b2.open(approved_arb("100"), None)
    pnl_no = b2.settle_resolution("0xarb", {"no"})
    expect("NO resolution P&L == +3", pnl_no == D("3"))
    expect("profit identical regardless of outcome", pnl_yes == pnl_no)
    print()

    # --- Test 3: slippage makes the set cost more (still profitable here) ---
    print("Test 3: 0.5-cent slippage/leg -> set costs 0.98 not 0.97")
    b = PaperBroker(D("1000"), slippage_cents=D("0.005"), fee_bps=D("0"))
    pos = b.open(approved_arb("100"), None)
    # each fill: 0.485 and 0.495 -> 48.5 + 49.5 = 98
    expect("entry_cost == 98 (slippage applied)", pos.entry_cost == D("98"))
    pnl = b.settle_resolution("0xarb", {"yes"})
    expect("still profitable +$2 after slippage", pnl == D("2"))
    print()

    # --- Test 4: directional win and loss ---
    print("Test 4: directional YES @ 0.50, settle YES -> win; settle NO -> loss")
    def approved_dir() -> ApprovedPlan:
        plan = TradePlan(
            market_id="0xdir", question="q", strategy="momentum", kind="directional",
            legs=[Leg("yes", "Yes", "BUY", D("0.50"), D("100"))],
            edge_per_share=D("0.1"), reason="mom",
        )
        return ApprovedPlan(plan=plan, notional_usd=plan.cost, binding_constraint="t",
                            est_entry_fee=D("0"))

    bw = PaperBroker(D("1000"), D("0"), D("0"))
    bw.open(approved_dir(), None)
    expect("win: +$50 (100 shares pay $1, cost $50)", bw.settle_resolution("0xdir", {"yes"}) == D("50"))

    bl = PaperBroker(D("1000"), D("0"), D("0"))
    bl.open(approved_dir(), None)
    expect("loss: -$50 (shares pay $0)", bl.settle_resolution("0xdir", {"no"}) == D("-50"))
    print()

    # --- Test 5: close early into the book ---
    print("Test 5: directional close-out at 0.60 -> +$10")
    bc = PaperBroker(D("1000"), D("0"), D("0"))
    bc.open(approved_dir(), None)
    pnl = bc.close_position("0xdir", {"yes": D("0.60")})
    expect("close P&L == +10 (0.60 - 0.50 on 100)", pnl == D("10"))
    expect("position removed", "0xdir" not in bc.positions)
    print()

    # --- Test 6: equity marks open positions to mid ---
    print("Test 6: equity = cash + marked positions")
    be = PaperBroker(D("1000"), D("0"), D("0"))
    be.open(approved_dir(), None)  # cash 950, holds 100 YES bought at 0.50
    eq = be.equity({"yes": D("0.55")})
    expect("equity == 950 + 55 == 1005", eq == D("1005"))
    print()

    # --- Test 7: insufficient cash refuses the open ---
    print("Test 7: open larger than cash -> refused")
    bx = PaperBroker(D("50"), D("0"), D("0"))
    expect("refused (None)", bx.open(approved_arb("100"), None) is None)
    expect("cash untouched", bx.cash == D("50"))
    print()

    if failed:
        print("✗ Some tests failed.")
        sys.exit(1)
    print("All tests passed. ✓")
