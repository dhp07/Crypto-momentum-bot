"""
Configuration — the single source of truth for how the Polymarket bot behaves.

Mirrors `config/settings.py` from the crypto bot: strategy and risk parameters
live in a committed YAML file (`polybot/params.yaml`); secrets and per-deployment
values come from the environment. Pydantic validates everything at load time so a
typo fails loudly at startup rather than silently mis-trading.

Reads (market data) need no credentials — Polymarket's Gamma and CLOB endpoints
are public. Only live order placement needs a funded wallet and CLOB API keys,
which is why those env vars are optional here and only checked when live mode is
actually requested.
"""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


load_dotenv()


# ============================================================
# Validated config models
# ============================================================


class UniverseConfig(BaseModel):
    """Which markets the bot considers each cycle — a liquidity/volume filter."""

    max_markets: int = Field(gt=0, le=1000)
    min_liquidity_usd: float = Field(ge=0)
    min_volume_usd: float = Field(ge=0)
    only_binary: bool = True
    keywords: list[str] = Field(default_factory=list)  # empty = no keyword filter

    @field_validator("keywords")
    @classmethod
    def lower_keywords(cls, v: list[str]) -> list[str]:
        return [k.strip().lower() for k in v if k.strip()]


class ArbitrageConfig(BaseModel):
    """Complement-arbitrage strategy: buy YES+NO when their asks sum below $1."""

    enabled: bool = True
    # Minimum locked edge (per $1 pair) required to act, after the fee buffer.
    # 0.02 => only take arbs paying at least 2 cents per pair.
    min_edge: float = Field(gt=0, lt=1)
    # Modeled cost/slack per pair: fees + expected slippage crossing the spread.
    fee_buffer: float = Field(ge=0, lt=1)
    # Skip books thinner than this many shares on either leg (can't fill size).
    min_leg_depth_shares: float = Field(ge=0)


class MomentumConfig(BaseModel):
    """Directional strategy: ride an outcome whose probability is trending up."""

    enabled: bool = False
    lookback_snapshots: int = Field(gt=1)
    # Required rise in mid price (in probability points) over the lookback.
    min_move: float = Field(gt=0, lt=1)
    # Don't chase once a token is this expensive — capped upside near $1.
    max_entry_price: float = Field(gt=0, lt=1)
    # Don't buy lottery tickets below this — thin, noisy, resolution-risk heavy.
    min_entry_price: float = Field(gt=0, lt=1)


class StrategyConfig(BaseModel):
    arbitrage: ArbitrageConfig
    momentum: MomentumConfig


class SizingConfig(BaseModel):
    """Position sizing — a fixed fraction of bankroll per opened plan."""

    bankroll_fraction: float = Field(gt=0, le=0.25)  # cap at 25% — more is reckless
    max_concurrent_positions: int = Field(gt=0, le=50)
    min_order_usd: float = Field(gt=0)
    max_order_usd: float = Field(gt=0)

    @field_validator("max_order_usd")
    @classmethod
    def max_ge_min(cls, v: float, info) -> float:
        mn = info.data.get("min_order_usd")
        if mn is not None and v < mn:
            raise ValueError(f"max_order_usd ({v}) must be >= min_order_usd ({mn})")
        return v


class RiskConfig(BaseModel):
    """Circuit breakers, in the prediction-market frame."""

    daily_loss_kill_switch: float = Field(gt=0, le=0.5)   # halt at -X% on the day
    max_total_exposure: float = Field(gt=0, le=1.0)       # cap deployed capital fraction
    consecutive_loss_limit: int = Field(gt=0)
    auto_reset_enabled: bool = False


class ExecutionConfig(BaseModel):
    """Paper-fill realism knobs (in cents of share price) and fee assumption."""

    # Modeled adverse fill vs. the quoted limit, in cents (0.01 = one cent/share).
    assumed_slippage_cents: float = Field(ge=0)
    # Polymarket charges no trading fee today; kept configurable for realism/robustness.
    fee_bps: float = Field(ge=0)


class LoggingConfig(BaseModel):
    log_all_plans: bool = True
    log_rejections: bool = True
    log_fills: bool = True


class PolyConfig(BaseModel):
    """Complete bot configuration."""

    universe: UniverseConfig
    strategy: StrategyConfig
    sizing: SizingConfig
    risk: RiskConfig
    execution: ExecutionConfig
    logging: LoggingConfig


# ============================================================
# Loading
# ============================================================


def get_package_root() -> Path:
    return Path(__file__).parent


def load_config(config_path: Path | str | None = None) -> PolyConfig:
    """Load and validate params.yaml. Raises on missing file or invalid values."""
    if config_path is None:
        config_path = get_package_root() / "params.yaml"
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"polybot config not found at {config_path}. "
            f"Expected the committed polybot/params.yaml."
        )
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    raw.pop("mode", None)  # informational only; real mode comes from env
    return PolyConfig(**raw)


# ============================================================
# Environment-based settings (secrets + per-deployment)
# ============================================================


class EnvSettings:
    """Environment-sourced config: mode, bankroll, endpoints, optional wallet creds."""

    @property
    def mode(self) -> Literal["scan", "paper", "live"]:
        m = os.environ.get("POLYBOT_MODE", "paper").lower()
        if m not in ("scan", "paper", "live"):
            raise ValueError(f"POLYBOT_MODE must be scan|paper|live, got {m!r}")
        return m  # type: ignore[return-value]

    @property
    def bankroll_usd(self) -> Decimal:
        return Decimal(os.environ.get("POLYBOT_BANKROLL_USD", "1000"))

    @property
    def gamma_base_url(self) -> str:
        return os.environ.get("POLYBOT_GAMMA_URL", "https://gamma-api.polymarket.com")

    @property
    def clob_base_url(self) -> str:
        return os.environ.get("POLYBOT_CLOB_URL", "https://clob.polymarket.com")

    @property
    def request_timeout_s(self) -> float:
        return float(os.environ.get("POLYBOT_HTTP_TIMEOUT", "15"))

    # --- Live-only credentials. Optional here; validated when live mode runs. ---

    @property
    def wallet_private_key(self) -> str | None:
        v = os.environ.get("POLYMARKET_PRIVATE_KEY", "").strip()
        return v or None

    @property
    def clob_api_key(self) -> str | None:
        v = os.environ.get("POLYMARKET_CLOB_API_KEY", "").strip()
        return v or None

    def require_live_credentials(self) -> None:
        """Called before any live order path. Fails loudly if creds are absent."""
        missing = [
            name
            for name, val in (
                ("POLYMARKET_PRIVATE_KEY", self.wallet_private_key),
                ("POLYMARKET_CLOB_API_KEY", self.clob_api_key),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                "Live mode requires wallet credentials. Missing: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in. "
                "Never commit real keys."
            )

    @property
    def log_level(self) -> str:
        return os.environ.get("POLYBOT_LOG_LEVEL", "INFO").upper()


env = EnvSettings()


# ============================================================
# Self-test
# ============================================================


if __name__ == "__main__":
    """
    Verify the committed config loads and validates:
        python3 -m polybot.config
    """
    import sys

    failed = False

    def expect(name: str, condition: bool) -> None:
        global failed
        print(f"  {'✓' if condition else '✗'} {name}")
        if not condition:
            failed = True

    print("Loading polybot/params.yaml ...")
    cfg = load_config()
    expect("universe.max_markets > 0", cfg.universe.max_markets > 0)
    expect("arbitrage enabled by default", cfg.strategy.arbitrage.enabled)
    expect("arb min_edge in (0,1)", 0 < cfg.strategy.arbitrage.min_edge < 1)
    expect("bankroll_fraction <= 0.25", cfg.sizing.bankroll_fraction <= 0.25)
    expect("max_order >= min_order",
           cfg.sizing.max_order_usd >= cfg.sizing.min_order_usd)
    expect("kill switch in (0,0.5]", 0 < cfg.risk.daily_loss_kill_switch <= 0.5)
    print()

    print("Environment settings:")
    print(f"  mode         = {env.mode}")
    print(f"  bankroll_usd = {env.bankroll_usd}")
    print(f"  gamma_url    = {env.gamma_base_url}")
    print(f"  clob_url     = {env.clob_base_url}")
    expect("mode is valid", env.mode in ("scan", "paper", "live"))
    expect("bankroll positive", env.bankroll_usd > 0)

    # Validation should reject a bad bankroll_fraction
    print()
    print("Rejects an out-of-range bankroll_fraction:")
    try:
        SizingConfig(
            bankroll_fraction=0.9, max_concurrent_positions=5,
            min_order_usd=5, max_order_usd=100,
        )
        expect("rejected reckless 90% sizing", False)
    except Exception:
        expect("rejected reckless 90% sizing", True)

    if failed:
        print("\n✗ Some tests failed.")
        sys.exit(1)
    print("\nAll tests passed. ✓")
