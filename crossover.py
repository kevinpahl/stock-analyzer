"""Scenario forecast of the next SMA 9 / SMA 20 crossing, plus an outlook for liquidity (volume).

Nothing here is a prediction. The crossing forecast simulates many possible price paths (bootstrapped from the
symbol's own recent moves, with the recent trend damped) and reports when the averages cross in those paths.
The liquidity outlook projects volume from its usual intraday rhythm (or its recent trend on daily bars).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sma_paths(tail: np.ndarray, paths: np.ndarray, w: int) -> np.ndarray:
    """SMA of length w at each future step (columns) for each simulated path (rows).
    `tail` = the last >= w real closes, `paths` = (n, H) simulated future closes."""
    n, H = paths.shape
    full = np.hstack([np.tile(tail[-w:], (n, 1)), paths])
    cs = np.hstack([np.zeros((n, 1)), np.cumsum(full, axis=1)])
    e = np.arange(w + 1, w + H + 1)
    return (cs[:, e] - cs[:, e - w]) / w


def trigger_price(close: np.ndarray, fast: int = 9, slow: int = 20) -> float | None:
    """The next close that would put SMA fast exactly level with SMA slow."""
    if len(close) < slow:
        return None
    s_f = close[-(fast - 1):].sum()
    s_s = close[-(slow - 1):].sum()
    denom = 1 / fast - 1 / slow
    return float((s_s / slow - s_f / fast) / denom)


def cross_history(df: pd.DataFrame, fast: int = 9, slow: int = 20, ahead: int = 10) -> dict:
    """How this symbol's own past crossings worked out: share followed by a move the 'right' way over `ahead` bars."""
    c = df["Close"].dropna()
    f, s = c.rolling(fast).mean(), c.rolling(slow).mean()
    sg = np.sign(f - s)
    prev = sg.shift(1)
    gold = (sg > 0) & (prev < 0)
    death = (sg < 0) & (prev > 0)
    fwd = c.shift(-ahead) / c - 1
    out = {}
    for name, m, sign in (("golden", gold, 1), ("death", death, -1)):
        r = fwd[m].dropna()
        out[name] = {"n": int(m.sum()), "n_scored": int(len(r)),
                     "hit": float((r * sign > 0).mean() * 100) if len(r) else None,
                     "avg": float(r.mean() * 100) if len(r) else None}
    out["ahead"] = ahead
    return out


def cross_forecast(df: pd.DataFrame, fast: int = 9, slow: int = 20, horizon: int = 30, n_paths: int = 3000,
                   seed: int = 42) -> dict:
    c = df["Close"].dropna().to_numpy(float)
    if len(c) < max(slow + 20, 60):
        return {"ok": False, "why": "Not enough bars yet (need about 60)."}
    cs = pd.Series(c)
    f_now = float(cs.rolling(fast).mean().iloc[-1])
    s_now = float(cs.rolling(slow).mean().iloc[-1])
    gap_hist = (cs.rolling(fast).mean() - cs.rolling(slow).mean()).dropna()
    s0 = float(np.sign(gap_hist.iloc[-1]))
    if s0 == 0:
        nz = gap_hist[gap_hist != 0]
        s0 = float(np.sign(nz.iloc[-1])) if len(nz) else 1.0

    r = np.diff(np.log(c))[-120:]
    mu = 0.3 * float(r[-20:].mean())               # damp the recent trend: trends fade more often than not
    centred = r - r.mean()
    rng = np.random.default_rng(seed)
    draws = rng.choice(centred, size=(n_paths, horizon), replace=True) + mu
    paths = c[-1] * np.exp(np.cumsum(draws, axis=1))

    pf, ps = _sma_paths(c, paths, fast), _sma_paths(c, paths, slow)
    crossed = (pf - ps) * s0 < 0
    any_c = crossed.any(axis=1)
    first = np.where(any_c, crossed.argmax(axis=1) + 1, 0)
    hit = first[any_c]
    prob = float(any_c.mean())
    res = {"ok": True, "state": "above" if s0 > 0 else "below",
           "gap_pct": (f_now / s_now - 1) * 100, "kind": "Death cross" if s0 > 0 else "Golden cross",
           "bias": "bearish" if s0 > 0 else "bullish", "prob": prob * 100, "horizon": horizon,
           "median": float(np.median(hit)) if len(hit) else None,
           "q25": float(np.percentile(hit, 25)) if len(hit) else None,
           "q75": float(np.percentile(hit, 75)) if len(hit) else None,
           "trigger": trigger_price(c, fast, slow), "last": float(c[-1]),
           "pf_med": np.median(pf, axis=0), "ps_med": np.median(ps, axis=0),
           "p10": np.percentile(paths, 10, axis=0), "p90": np.percentile(paths, 90, axis=0),
           "f_now": f_now, "s_now": s_now, "history": cross_history(df, fast, slow)}
    # was the gap already closing? (a widening gap makes a near-term cross less likely)
    if len(gap_hist) >= 6:
        g_now, g_then = abs(gap_hist.iloc[-1]), abs(gap_hist.iloc[-6])
        res["closing"] = bool(g_now < g_then)
    else:
        res["closing"] = None
    return res


def liquidity_forecast(df: pd.DataFrame, horizon: int = 30, daily: bool = False) -> dict:
    """Expected volume for the next `horizon` bars versus the last 20 bars."""
    v = df["Volume"].fillna(0).astype(float)
    if len(v) < 30 or v.sum() <= 0:
        return {"ok": False, "why": "No volume data for this symbol."}
    base = float(v.iloc[-20:].mean())
    if base <= 0:
        return {"ok": False, "why": "No recent volume."}
    method = "trend"
    fc = None
    idx = df.index
    if not daily and hasattr(idx, "normalize") and idx.normalize().nunique() >= 3:
        key = np.asarray(idx.hour * 60 + idx.minute)
        days = idx.normalize()
        today = days[-1]
        prior = pd.Series(v.to_numpy()[days < today], index=key[days < today])
        prof = prior.groupby(level=0).median()
        if len(prof) >= 5 and (prof > 0).any():
            keys = sorted(prof.index)
            last_key = int(key[-1])
            pos = int(np.searchsorted(keys, last_key, side="right"))     # next slot after the last bar
            nxt = [keys[(pos + i) % len(keys)] for i in range(horizon)]
            tv = pd.Series(v.to_numpy()[days == today], index=key[days == today])
            both = pd.concat([tv.rename("t"), prof.reindex(tv.index).rename("p")], axis=1).dropna()
            both = both[both["p"] > 0]
            ratio = float(np.clip((both["t"] / both["p"]).median(), 0.3, 3.0)) if len(both) >= 3 else 1.0
            fc = np.array([float(prof[k]) * ratio for k in nxt])
            method = "rhythm"
    if fc is None:
        ew = float(v.ewm(span=10).mean().iloc[-1])
        y = np.log(v.iloc[-20:].to_numpy() + 1)
        slope = float(np.clip(np.polyfit(np.arange(len(y)), y, 1)[0], -0.05, 0.05))
        fc = ew * np.exp(0.5 * slope * np.arange(1, horizon + 1))
    near = fc[:min(horizon, 10)]
    change = float(near.mean() / base - 1) * 100
    label = "Uptick" if change >= 10 else "Downtick" if change <= -10 else "Steady"
    recent = float(v.iloc[-5:].mean() / base - 1) * 100
    return {"ok": True, "forecast": fc, "base": base, "change": change, "label": label, "method": method,
            "recent_vs_avg": recent}


def depth_trend(hist: list) -> dict | None:
    """Change in resting order-book size over the recorded snapshots (coins only)."""
    if not hist or len(hist) < 5:
        return None
    def usd(s):
        return sum(p * q for p, q in s["bids"]) + sum(p * q for p, q in s["asks"])
    def bid_share(s):
        b = sum(p * q for p, q in s["bids"])
        return b / usd(s) * 100
    k = max(2, len(hist) // 4)
    first, last = np.mean([usd(s) for s in hist[:k]]), np.mean([usd(s) for s in hist[-k:]])
    b0, b1 = np.mean([bid_share(s) for s in hist[:k]]), np.mean([bid_share(s) for s in hist[-k:]])
    ch = (last / first - 1) * 100
    return {"change": float(ch), "label": "Uptick" if ch >= 10 else "Downtick" if ch <= -10 else "Steady",
            "bid_share_from": float(b0), "bid_share_to": float(b1), "n": len(hist)}
