# polybot — a Polymarket prediction-market bot

`polybot` trades **binary outcome tokens** on [Polymarket](https://polymarket.com):
shares that pay **$1** if an outcome resolves true and **$0** if it resolves
false, and that trade between those poles as a live probability. It lives
alongside the crypto momentum bot in `src/` and is built to the same standard —
`Decimal` money math, pydantic-validated config, and a runnable self-test at the
bottom of every module.

## What it does

The bot's headline strategy is **complement arbitrage**, a risk-free edge unique
to prediction markets:

> In a binary market, YES and NO are complements — exactly one pays $1 at
> resolution. So a full set (1 YES + 1 NO) is always worth exactly $1. If the two
> best asks sum to *less* than $1 — say $0.48 + $0.49 = $0.97 — you buy both for
> $0.97 and redeem for $1.00, locking **$0.03 per pair regardless of the
> outcome.**

This generalizes to categorical markets (buy one share of every outcome for less
than $1). A second, optional **momentum** strategy makes directional bets on
outcomes whose implied probability is trending up — the prediction-market cousin
of the crypto bot's breakout, off by default until validated on paper.

Every plan passes through a **risk gate** (fixed-fraction sizing, exposure cap,
daily kill switch, consecutive-loss pause) before a **paper broker** simulates the
fills and settles them at resolution.

## Architecture

```
market + books  ->  strategies      ->  risk gate  ->  paper broker  ->  settlement
(clients/)          (strategy/)          (risk.py)      (execution.py)   (execution.py)
                         │                                                     │
                         └──────────────── engine.py orchestrates ────────────┘
```

| Module | Responsibility |
|---|---|
| `models.py` | Domain types: `Market`, `Outcome`, `OrderBook`, `TradePlan`, `Leg` |
| `config.py` / `params.yaml` | Validated strategy + risk parameters; env-based secrets |
| `clients/gamma.py` | Reads the market universe from the public Gamma API |
| `clients/clob.py` | Reads live order books from the public CLOB API |
| `strategy/arbitrage.py` | Complement arbitrage (primary, risk-free) |
| `strategy/momentum.py` | Directional momentum (optional, off by default) |
| `risk.py` | The mandatory sizing + circuit-breaker checkpoint |
| `execution.py` | Paper broker: fills, mark-to-market, settlement |
| `engine.py` | Orchestrates the whole pipeline over market snapshots |
| `cli.py` | `scan` / `paper` / `selftest` entrypoints |

## Running it

```bash
# Install the (small) dependency set
pip install -r polybot/requirements.txt

# Verify everything offline — no network, no money
python3 -m polybot.cli selftest

# Read-only: pull live markets and print any arbitrage found
python3 -m polybot.cli scan

# Paper trade: simulate fills against live books with a virtual bankroll
python3 -m polybot.cli paper
```

Each module is also independently runnable, which is the fastest way to see one
piece in isolation:

```bash
python3 -m polybot.engine       # full-pipeline integration test
python3 -m polybot.strategy.arbitrage
python3 -m polybot.risk
```

## Configuration

- **`polybot/params.yaml`** (committed) — universe filters, strategy thresholds,
  sizing, and circuit breakers. Edit and restart to apply.
- **Environment** (`.env`, never committed) — mode, bankroll, endpoints, and the
  live-only wallet credentials. See the `polybot` section of `.env.example`.

`scan` and `paper` need **no credentials** — Polymarket's data APIs are public.
Only live order placement needs a funded Polygon wallet and CLOB API keys.

## Safety

- **No live trading is wired.** `execution.py` ships a paper broker only; a
  `LiveBroker` (signed EIP-712 CLOB orders) would implement the same
  open/close/settle surface, so the engine wouldn't change. This is deliberate —
  the entire decision path is exercised without risking capital.
- Circuit breakers (`risk.py`): a daily-loss kill switch, a total-exposure cap,
  and a consecutive-loss pause. Breakers require a manual restart to clear.
- The "risk-free" arbitrage edge is only risk-free under the usual caveats — both
  legs must fill, the market must resolve validly, and capital is locked until
  resolution. The configurable `fee_buffer` keeps marginal, illusory edges from
  being taken.

## Disclaimer

Learning project. Trading — including prediction markets — carries real risk of
loss. Do not deploy capital you cannot afford to lose.
