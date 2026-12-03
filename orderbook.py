"""Live order-book snapshots for coins from Coinbase's free public API (no key needed).
Yahoo Finance has no order book, and free order books for stocks don't exist, so this is crypto only."""
from __future__ import annotations

import json
import urllib.request

import pandas as pd


def fetch_book(sym: str, timeout: float = 5.0) -> dict | None:
    """Top ~50 aggregated bid and ask levels for e.g. BTC-USD. Returns None if the coin isn't listed or the
    request fails."""
    url = f"https://api.exchange.coinbase.com/products/{sym}/book?level=2"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "stock-analyzer/1.0", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read().decode())
        bids = [[float(p), float(s)] for p, s, *_ in j.get("bids", [])]
        asks = [[float(p), float(s)] for p, s, *_ in j.get("asks", [])]
        if not bids or not asks:
            return None
        return {"t": pd.Timestamp.now(), "bids": bids, "asks": asks}
    except Exception:
        return None


def book_stats(snap: dict) -> dict:
    """Spread and how lopsided the visible book is (dollar size of bids vs asks)."""
    bid_usd = sum(p * s for p, s in snap["bids"])
    ask_usd = sum(p * s for p, s in snap["asks"])
    b0, a0 = snap["bids"][0][0], snap["asks"][0][0]
    return {"bid": b0, "ask": a0, "spread_pct": (a0 - b0) / ((a0 + b0) / 2) * 100,
            "bid_usd": bid_usd, "ask_usd": ask_usd, "imbalance": bid_usd / (bid_usd + ask_usd) * 100,
            "span_pct": (snap["asks"][-1][0] - snap["bids"][-1][0]) / ((a0 + b0) / 2) * 100}
