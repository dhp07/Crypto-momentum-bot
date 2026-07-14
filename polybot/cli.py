"""
Command-line entrypoint for the Polymarket bot.

    python3 -m polybot.cli scan       # read-only: find & print live opportunities
    python3 -m polybot.cli paper      # simulate fills against live books (no money)
    python3 -m polybot.cli selftest   # run every module's self-test, offline

`scan` and `paper` reach the public Gamma + CLOB APIs and place NOTHING real.
Live order placement (a signed-order broker) is intentionally not wired here;
the paper broker exercises the entire decision path safely.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from decimal import Decimal

import httpx

from polybot.config import env, load_config
from polybot.clients.gamma import GammaClient
from polybot.clients.clob import ClobClient
from polybot.models import Market
from polybot.risk import RiskGate, RiskParams
from polybot.execution import PaperBroker
from polybot.engine import PolyEngine
from polybot.strategy.arbitrage import ComplementArbitrageStrategy
from polybot.strategy.momentum import MomentumStrategy


logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# Wiring helpers
# ------------------------------------------------------------


def _build_strategies(cfg) -> list:
    strategies = []
    if cfg.strategy.arbitrage.enabled:
        strategies.append(ComplementArbitrageStrategy(cfg.strategy.arbitrage))
    if cfg.strategy.momentum.enabled:
        strategies.append(MomentumStrategy(cfg.strategy.momentum))
    if not strategies:
        raise SystemExit("No strategies enabled in params.yaml — nothing to do.")
    return strategies


def _filter_universe(cfg, markets: list[Market]) -> list[Market]:
    """Apply the universe filters (liquidity, volume, binary, keywords, cap)."""
    u = cfg.universe
    kept: list[Market] = []
    for m in markets:
        if u.only_binary and not m.is_binary:
            continue
        if m.liquidity_usd < Decimal(str(u.min_liquidity_usd)):
            continue
        if m.volume_usd < Decimal(str(u.min_volume_usd)):
            continue
        if u.keywords and not any(k in m.question.lower() for k in u.keywords):
            continue
        kept.append(m)
        if len(kept) >= u.max_markets:
            break
    return kept


def _fetch_books_for(clob: ClobClient, markets: list[Market], max_books: int):
    """Fetch books for markets until we hit the book budget. Returns {market: books}."""
    out = {}
    calls = 0
    for m in markets:
        if calls >= max_books:
            break
        books = clob.get_books(m.token_ids)
        calls += len(m.token_ids)
        if len(books) == len(m.token_ids):  # only usable if every leg has a book
            out[m.condition_id] = (m, books)
    return out


# ------------------------------------------------------------
# Commands
# ------------------------------------------------------------


def cmd_scan(args) -> int:
    cfg = load_config()
    gamma = GammaClient(env.gamma_base_url, env.request_timeout_s)
    clob = ClobClient(env.clob_base_url, env.request_timeout_s)
    strategies = _build_strategies(cfg)

    print(f"Fetching up to {args.limit} active markets from Gamma …")
    try:
        markets = gamma.fetch_active_markets(limit=args.limit)
    except httpx.HTTPError as e:
        print(f"✗ Could not reach Gamma API: {e}")
        print("  (Network egress may be restricted in this environment.)")
        return 2

    universe = _filter_universe(cfg, markets)
    print(f"  {len(markets)} fetched -> {len(universe)} pass the universe filter "
          f"(min_liq=${cfg.universe.min_liquidity_usd}, min_vol=${cfg.universe.min_volume_usd})")
    if not universe:
        print("  Nothing to scan. Try loosening filters in polybot/params.yaml.")
        return 0

    print(f"Fetching order books (budget: {args.max_books} book calls) …")
    try:
        priced = _fetch_books_for(clob, universe, args.max_books)
    except httpx.HTTPError as e:
        print(f"✗ Could not reach CLOB API: {e}")
        return 2

    opportunities = 0
    from polybot.strategy.base import MarketContext
    for market, books in priced.values():
        ctx = MarketContext(market=market, books=books)
        for strat in strategies:
            for plan in strat.evaluate(ctx):
                opportunities += 1
                print()
                print(f"  ● [{plan.strategy}] {market.question[:70]}")
                print(f"    edge/share: {plan.edge_per_share}   {plan.reason}")
                for leg in plan.legs:
                    print(f"      {leg.side} {leg.outcome_name} @ {leg.limit_price}")

    print()
    print(f"Scanned {len(priced)} priced markets — found {opportunities} opportunit"
          f"{'y' if opportunities == 1 else 'ies'}.")
    if opportunities == 0:
        print("  No live edge right now — expected; real arbs are rare and fleeting.")
    return 0


def cmd_paper(args) -> int:
    cfg = load_config()
    gamma = GammaClient(env.gamma_base_url, env.request_timeout_s)
    clob = ClobClient(env.clob_base_url, env.request_timeout_s)
    strategies = _build_strategies(cfg)

    bankroll = env.bankroll_usd
    broker = PaperBroker(
        starting_cash=bankroll,
        slippage_cents=Decimal(str(cfg.execution.assumed_slippage_cents)),
        fee_bps=Decimal(str(cfg.execution.fee_bps)),
    )
    gate = RiskGate(RiskParams.from_config(cfg))
    engine = PolyEngine(cfg, strategies, gate, broker, bankroll)

    print(f"Paper trading with a ${bankroll} virtual bankroll (no real money).")
    try:
        markets = gamma.fetch_active_markets(limit=args.limit)
    except httpx.HTTPError as e:
        print(f"✗ Could not reach Gamma API: {e}")
        return 2
    universe = _filter_universe(cfg, markets)
    try:
        priced = _fetch_books_for(clob, universe, args.max_books)
    except httpx.HTTPError as e:
        print(f"✗ Could not reach CLOB API: {e}")
        return 2

    total_opened = 0
    for market, books in priced.values():
        actions = engine.process_market(market, books)
        for a in actions:
            if a.action == "opened":
                total_opened += 1
                print(f"  OPENED [{a.strategy}] {market.question[:60]} — {a.detail}")

    print()
    print(f"Cycle complete. Opened {total_opened} paper position(s).")
    st = engine.status()
    print(f"  cash=${st['cash']:.2f}  open={st['num_open']}  "
          f"realized_pnl=${st['realized_pnl']:.2f}  fills={st['num_fills']}")
    print("  Note: positions settle when their markets resolve — a real paper run")
    print("  persists state across days. This single cycle just demonstrates the path.")
    return 0


def cmd_selftest(args) -> int:
    modules = [
        "polybot.models",
        "polybot.config",
        "polybot.clients.gamma",
        "polybot.clients.clob",
        "polybot.strategy.arbitrage",
        "polybot.strategy.momentum",
        "polybot.risk",
        "polybot.execution",
        "polybot.engine",
    ]
    print(f"Running {len(modules)} module self-tests (offline)…\n")
    any_failed = False
    for mod in modules:
        result = subprocess.run(
            [sys.executable, "-m", mod],
            capture_output=True, text=True,
        )
        ok = result.returncode == 0
        print(f"  {'✓' if ok else '✗'} {mod}")
        if not ok:
            any_failed = True
            print(result.stdout)
            print(result.stderr)
    print()
    if any_failed:
        print("✗ Some module self-tests failed.")
        return 1
    print("All module self-tests passed. ✓")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="polybot", description="Polymarket trading bot")
    parser.add_argument("--log-level", default=env.log_level,
                        help="DEBUG, INFO, WARNING, ERROR")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="read-only: find & print live opportunities")
    p_scan.add_argument("--limit", type=int, default=100, help="markets to pull from Gamma")
    p_scan.add_argument("--max-books", type=int, default=40, help="CLOB book-call budget")
    p_scan.set_defaults(func=cmd_scan)

    p_paper = sub.add_parser("paper", help="simulate fills against live books")
    p_paper.add_argument("--limit", type=int, default=100)
    p_paper.add_argument("--max-books", type=int, default=40)
    p_paper.set_defaults(func=cmd_paper)

    p_self = sub.add_parser("selftest", help="run every module self-test offline")
    p_self.set_defaults(func=cmd_selftest)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
