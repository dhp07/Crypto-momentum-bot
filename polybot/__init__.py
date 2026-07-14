"""
polybot — a prediction-market trading bot for Polymarket.

Where the sibling `src/` package trades volume-confirmed breakouts on Coinbase
spot pairs, `polybot` trades *binary outcome tokens* on Polymarket: shares that
pay $1 if an outcome resolves true and $0 if it resolves false, and that trade
between those two poles as a live probability.

The package is organized like the crypto bot so the two read as one project:

    market data  ->  strategy  ->  risk gate  ->  paper broker  ->  settlement
    (clients/)       (strategy/)   (risk.py)      (execution.py)    (execution.py)

Every module ends with a `python3 -m polybot.<module>` self-test, so the whole
bot can be verified with no network and no real money.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
