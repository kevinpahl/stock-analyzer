"""Plotly figures with one consistent, clean style (works in light and dark themes)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN, BLUE, GRAY = "#16a34a", "#dc2626", "#2563eb", "#94a3b8"
GRID = "rgba(128,128,128,0.16)"
MA = {"SMA 9": ("SMA9", "#f59e0b"), "SMA 20": ("SMA20", "#2563eb"),
      "SMA 50": ("SMA50", "#7c3aed"), "SMA 200": ("SMA200", "#64748b")}


def _style(fig: go.Figure, height: int, rangebreaks: list | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=30, b=8), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
                      xaxis_rangeslider_visible=False, bargap=0.15)
    fig.update_xaxes(showgrid=False, showline=True, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    if rangebreaks:
        fig.update_xaxes(rangebreaks=rangebreaks)
    return fig


def _snap(idx: pd.DatetimeIndex, dt, intraday: bool, exact: bool):
    """Position of the bar that a signal dated `dt` belongs to (None if it isn't on this chart)."""
    if exact:        # signals were computed on these very bars: put each one on its own bar
        pos = int(idx.get_indexer([dt])[0])
        return pos if pos >= 0 else None
    if intraday:     # signals are daily: put them on the last bar of that day
        pos = idx.searchsorted(dt.normalize() + pd.Timedelta(days=1)) - 1
        if pos < 0 or idx[pos].normalize() != dt.normalize():
            return None
        return int(pos)
    pos = idx.searchsorted(dt)   # daily/weekly/monthly bars: the bar that contains that date
    if pos >= len(idx) or (pos > 0 and idx[pos] - dt > (idx[pos] - idx[pos - 1])):
        return None
    return int(pos)


def _add_arrows(fig, d: pd.DataFrame, signals: pd.DataFrame, intraday: bool, exact: bool = False):
    """Buy / sell arrows on the price panel, snapped to the bar that contains each signal date."""
    span = float(d["High"].max() - d["Low"].min()) or 1.0
    pad = 0.035 * span
    idx = d.index
    pts = {"buy": ([], [], []), "sell": ([], [], [])}
    seen = set()
    for dt, r in signals.iterrows():
        pos = _snap(idx, dt, intraday, exact)
        if pos is None:
            continue
        if (pos, r["side"]) in seen:
            continue
        seen.add((pos, r["side"]))
        bar = d.iloc[pos]
        y = bar["Low"] - pad if r["side"] == "buy" else bar["High"] + pad
        label = ("STRONG " if r["strong"] else "") + r["side"].upper()
        when = f"{dt:%b %d, %H:%M}" if exact else f"{dt:%b %d, %Y}"
        pts[r["side"]][0].append(idx[pos])
        pts[r["side"]][1].append(float(y))
        pts[r["side"]][2].append(f"{label} signal<br>{when} · score {r['score']:+.2f}")
    for side, sym, color, name in (("buy", "triangle-up", UP, "Buy signal"), ("sell", "triangle-down", DOWN, "Sell signal")):
        xs, ys, tx = pts[side]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name, text=tx, hoverinfo="text",
                                     marker=dict(symbol=sym, size=14, color=color,
                                                 line=dict(color="white", width=1.2))), row=1, col=1)


def price_chart(df: pd.DataFrame, start, end, chart_type: str, overlays: list[str],
                panels: list[str], interval: str, intraday: bool = False, us_hours: bool = True,
                prepost: bool = False, trades_24_7: bool = False, signals=None,
                signals_exact: bool = False) -> go.Figure:
    """df must already contain indicator columns (see analyzer.add_indicators).
    `signals`: optional DataFrame from analyzer.signal_points; drawn as buy (up) and sell (down) arrows."""
    d = df.loc[start:end]
    n = len(panels)
    heights = [1.0] if n == 0 else [0.64] + [0.36 / n] * n
    fig = make_subplots(rows=1 + n, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.025)

    if chart_type == "Candles":
        fig.add_trace(go.Candlestick(
            x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price",
            increasing_line_color=UP, decreasing_line_color=DOWN,
            increasing_fillcolor=UP, decreasing_fillcolor=DOWN), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=d.index, y=d["Close"], name="Close",
                                 line=dict(color=BLUE, width=2)), row=1, col=1)

    for name in overlays:
        if name in MA:
            col, color = MA[name]
            if d[col].notna().any():
                fig.add_trace(go.Scatter(x=d.index, y=d[col], name=name,
                                         line=dict(color=color, width=1.4)), row=1, col=1)
        elif name == "Bollinger bands":
            edge = dict(color="rgba(100,116,139,0.6)", width=1, dash="dot")
            fig.add_trace(go.Scatter(x=d.index, y=d["BB_high"], name="Upper band", line=edge), row=1, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["BB_low"], name="Lower band", line=edge,
                                     fill="tonexty", fillcolor="rgba(100,116,139,0.08)"), row=1, col=1)

    r = 2
    for p in panels:
        if p == "Volume":
            colors = np.where(d["Close"] >= d["Open"], UP, DOWN).tolist()
            fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=colors, marker_opacity=0.55,
                                 name="Volume", showlegend=False), row=r, col=1)
            fig.update_yaxes(title_text="Volume", row=r, col=1)
        elif p == "RSI":
            fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI",
                                     line=dict(color="#0d9488", width=1.5)), row=r, col=1)
            for lvl in (30, 70):
                fig.add_hline(y=lvl, line_dash="dot", line_color="rgba(128,128,128,0.6)", row=r, col=1)
            fig.update_yaxes(range=[0, 100], title_text="RSI", row=r, col=1)
        elif p == "MACD":
            hist = d["MACD_hist"]
            fig.add_trace(go.Bar(x=d.index, y=hist, marker_color=np.where(hist >= 0, UP, DOWN).tolist(),
                                 marker_opacity=0.5, name="MACD hist", showlegend=False), row=r, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD",
                                     line=dict(color=BLUE, width=1.3)), row=r, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["MACD_signal"], name="Signal",
                                     line=dict(color="#f59e0b", width=1.3)), row=r, col=1)
            fig.update_yaxes(title_text="MACD", row=r, col=1)
        r += 1
    if signals is not None and len(signals) and len(d):
        _add_arrows(fig, d, signals, intraday and interval != "Daily" and interval != "1d", signals_exact)
    if trades_24_7:  # crypto never closes, so nothing to hide
        breaks = None
    elif intraday:  # hide nights and weekends so intraday bars sit side by side
        breaks = [dict(bounds=["sat", "mon"])]
        if us_hours:
            breaks.append(dict(bounds=[20, 4] if prepost else [16, 9.5], pattern="hour"))
    else:
        breaks = [dict(bounds=["sat", "mon"])] if interval == "Daily" else None
    return _style(fig, 460 + 150 * n, breaks)


def equity_chart(eq: pd.DataFrame) -> go.Figure:
    dd = eq / eq.cummax() - 1
    colors = {"Strategy": (BLUE, "rgba(37,99,235,0.15)"), "Buy & hold": (GRAY, "rgba(148,163,184,0.15)")}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                        subplot_titles=("Growth of $1", "Drawdown"))
    for c in eq.columns:
        line, fill = colors.get(c, (BLUE, "rgba(37,99,235,0.15)"))
        fig.add_trace(go.Scatter(x=eq.index, y=eq[c], name=c, line=dict(color=line, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd[c], name=f"{c} drawdown", showlegend=False,
                                 line=dict(color=line, width=1), fill="tozeroy", fillcolor=fill), row=2, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    return _style(fig, 520)


def trades_chart(close: pd.Series, trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(x=close.index, y=close, name="Close", line=dict(color=GRAY, width=1.3)))
    if not trades.empty:
        fig.add_trace(go.Scatter(x=trades["Entry date"], y=trades["Entry price"], mode="markers", name="Buy",
                                 marker=dict(symbol="triangle-up", size=11, color=UP)))
        ex = trades[trades["Status"] == "closed"]
        fig.add_trace(go.Scatter(x=ex["Exit date"], y=ex["Exit price"], mode="markers", name="Sell",
                                 marker=dict(symbol="triangle-down", size=11, color=DOWN)))
    return _style(fig, 340)


def regime_chart(hist: pd.Series) -> go.Figure:
    """Market rating (0 = strongly bearish, 100 = strongly bullish) over time, with shaded zones."""
    fig = go.Figure()
    for lo, hi, col in [(0, 20, "rgba(153,27,27,0.14)"), (20, 40, "rgba(220,38,38,0.08)"),
                        (40, 60, "rgba(245,158,11,0.08)"), (60, 80, "rgba(22,163,74,0.08)"),
                        (80, 100, "rgba(10,125,51,0.14)")]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=col, line_width=0)
    fig.add_trace(go.Scatter(x=hist.index, y=hist, mode="lines", name="Market rating",
                             line=dict(color=BLUE, width=2.5)))
    fig.update_yaxes(range=[0, 100])
    return _style(fig, 300)


def group_bars(df: pd.DataFrame, col: str) -> go.Figure:
    d = df.dropna(subset=[col]).sort_values(col)
    fig = go.Figure(go.Bar(x=d[col], y=d["Business type"], orientation="h",
                           marker_color=[UP if v >= 0 else DOWN for v in d[col]],
                           text=[f"{v:+.1f}%" for v in d[col]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(ticksuffix="%")
    fig.update_layout(showlegend=False)
    return _style(fig, max(320, 28 * len(d) + 80))


def intraday_chart(df: pd.DataFrame, prev_close: float | None = None, name: str = "SPY",
                   breaks: str = "us") -> go.Figure:
    fig = go.Figure(go.Scatter(x=df.index, y=df["Close"], name=name, line=dict(color=BLUE, width=2)))
    if float(df["Volume"].sum()) > 0:
        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        vwap = (tp * df["Volume"]).cumsum() / df["Volume"].cumsum()
        fig.add_trace(go.Scatter(x=df.index, y=vwap, name="VWAP", line=dict(color="#f59e0b", width=1.3, dash="dot")))
    if prev_close:
        fig.add_hline(y=prev_close, line_dash="dash", line_color="rgba(128,128,128,0.6)",
                      annotation_text="Prev close", annotation_position="top left")
    return _style(fig, 300, None if breaks == "none" else
                  [dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")])


def _fmt_vol(v: float, measure: str) -> str:
    sign = "+" if v > 0 else "-" if v < 0 else ""
    a, pre = abs(v), ("$" if measure == "dollars" else "")
    return f"{sign}{pre}{a / 1e9:.1f}B" if a >= 1e9 else f"{sign}{pre}{a / 1e6:.0f}M"


def volume_waterfall(df: pd.DataFrame, measure: str = "dollars", mode: str = "total", frac: float = 1.0) -> go.Figure:
    """Waterfall of traded volume. mode='total': each step adds that group's volume today, ending in the total.
    mode='change': starts at the 20-day average pace and each step is the group's change vs that average."""
    col, avg = ("dollars", "avg_dollars") if measure == "dollars" else ("shares", "avg_shares")
    d = df.fillna(0).copy()
    if mode == "change":
        d["delta"] = d[col] - d[avg] * frac
        d = d.sort_values("delta", ascending=False)
        base = float((d[avg] * frac).sum())
        x = ["20-day average pace"] + list(d["name"]) + ["Today"]
        y = [base] + list(d["delta"]) + [0]
        kinds = ["absolute"] + ["relative"] * len(d) + ["total"]
        text = [_fmt_vol(base, measure).lstrip("+")] + [_fmt_vol(v, measure) for v in d["delta"]] + \
               [_fmt_vol(float(d[col].sum()), measure).lstrip("+")]
        inc, dec = UP, DOWN
    else:
        d = d.sort_values(col, ascending=False)
        x = list(d["name"]) + ["Total"]
        y = list(d[col]) + [0]
        kinds = ["relative"] * len(d) + ["total"]
        text = [_fmt_vol(v, measure).lstrip("+") for v in d[col]] + [_fmt_vol(float(d[col].sum()), measure).lstrip("+")]
        inc, dec = BLUE, DOWN
    scale, unit = (1e9, "$ billions") if measure == "dollars" else (1e6, "shares, millions")
    fig = go.Figure(go.Waterfall(
        x=x, y=[v / scale for v in y], measure=kinds, text=text, textposition="outside",
        connector=dict(line=dict(color=GRID)), increasing=dict(marker=dict(color=inc)),
        decreasing=dict(marker=dict(color=dec)), totals=dict(marker=dict(color="#475569")), cliponaxis=False))
    fig.update_xaxes(tickangle=-40)
    fig.update_yaxes(title_text=unit)
    fig.update_layout(showlegend=False)
    return _style(fig, 440)


def session_timeline(intervals: list[dict], now, colors: dict) -> go.Figure:
    """Gantt-style view of when each market is open, in US Eastern time, with a marker for 'now'."""
    fig = go.Figure()
    names = list(dict.fromkeys(i["name"] for i in intervals))
    for it in intervals:
        fig.add_trace(go.Bar(
            x=[(it["end"] - it["start"]).total_seconds() * 1000], y=[it["name"]], base=[it["start"]],
            orientation="h", marker_color=colors.get(it["name"], "#94a3b8"), showlegend=False,
            hovertemplate=f"{it['name']}<br>{it['start']:%a %H:%M} to {it['end']:%H:%M} ET<extra></extra>"))
    fig.add_shape(type="line", x0=now, x1=now, y0=0, y1=1, yref="paper", line=dict(color=DOWN, width=2, dash="dash"))
    fig.update_xaxes(type="date", range=[now - pd.Timedelta(hours=10), now + pd.Timedelta(hours=14)],
                     tickformat="%a %H:%M")
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1])
    fig.update_layout(barmode="overlay", hovermode="closest")
    return _style(fig, 90 + 32 * len(names))


def asia_lines(df: pd.DataFrame) -> go.Figure:
    """% move since each session's open, for several indexes on one US-Eastern clock."""
    fig = go.Figure()
    for col in df.columns:
        s = df[col].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s, name=col, mode="lines", line=dict(width=1.8)))
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(128,128,128,0.6)")
    fig.update_yaxes(ticksuffix="%")
    return _style(fig, 360)


def fan_chart(hist: pd.Series, cone_df: pd.DataFrame, name: str, weekend_gaps: bool = True) -> go.Figure:
    """Recent closes plus a widening 50% / 90% range for the coming sessions (no drift assumed)."""
    fig = go.Figure()
    x = list(cone_df.index)
    for lo, hi, fill, label in (("lo90", "hi90", "rgba(37,99,235,0.10)", "90% range"),
                                ("lo50", "hi50", "rgba(37,99,235,0.22)", "50% range")):
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(cone_df[hi]) + list(cone_df[lo])[::-1], fill="toself",
                                 fillcolor=fill, line=dict(width=0), hoverinfo="skip", name=label))
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name=name, line=dict(color=BLUE, width=2)))
    return _style(fig, 340, [dict(bounds=["sat", "mon"])] if weekend_gaps else None)


PALETTE = ["#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#7c3aed", "#0891b2",
           "#db2777", "#65a30d", "#ea580c", "#475569", "#0d9488", "#a16207"]
SCALES = ["% change", "Indexed (start = 100)", "Price"]


def compare_chart(series: dict, scale: str = "% change", breaks: str = "daily", prepost: bool = False,
                  signals: dict | None = None, intraday: bool = False, exact: bool = False,
                  height: int = 500) -> go.Figure:
    """Several symbols on one chart. `series` maps symbol -> Close series. Every line starts at the same point
    (0% or 100) so a $20 ETF and a $900 stock can be compared. `signals` maps symbol -> signal_points frame;
    buy/sell arrows sit on that symbol's line. `breaks`: 'daily' hides weekends, 'us' also hides US nights,
    'none' hides nothing (use it when 24/7 coins are on the chart)."""
    fig = go.Figure()
    pts = {"buy": ([], [], []), "sell": ([], [], [])}
    for i, (sym, s) in enumerate(series.items()):
        s = s.dropna()
        if len(s) < 2:
            continue
        base = float(s.iloc[0])
        if scale == "% change":
            y, hov = (s / base - 1) * 100, "%{y:+.2f}%"
        elif scale == "Price":
            y, hov = s, "%{y:,.2f}"
        else:
            y, hov = s / base * 100, "%{y:,.1f}"
        fig.add_trace(go.Scatter(x=y.index, y=y.values, name=sym, mode="lines",
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                                 hovertemplate=sym + ": " + hov + "<extra></extra>"))
        sg = (signals or {}).get(sym)
        if sg is not None and len(sg):
            for dt, r in sg.iterrows():
                pos = _snap(y.index, dt, intraday, exact)
                if pos is None:
                    continue
                label = ("STRONG " if r["strong"] else "") + r["side"].upper()
                when = f"{dt:%b %d, %H:%M}" if exact else f"{dt:%b %d, %Y}"
                pts[r["side"]][0].append(y.index[pos])
                pts[r["side"]][1].append(float(y.iloc[pos]))
                pts[r["side"]][2].append(f"{sym}: {label} signal<br>{when} · score {r['score']:+.2f}")
    for side, sym_, color, name in (("buy", "triangle-up", UP, "Buy signal"), ("sell", "triangle-down", DOWN, "Sell signal")):
        xs, ys, tx = pts[side]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name, text=tx, hoverinfo="text",
                                     marker=dict(symbol=sym_, size=13, color=color,
                                                 line=dict(color="white", width=1.2))))
    if scale != "Price":
        fig.add_hline(y=0 if scale == "% change" else 100, line_dash="dot", line_color="rgba(128,128,128,0.6)")
    fig.update_yaxes(title_text={"% change": "Change since start (%)", "Price": "Price"}.get(scale, "Indexed (start = 100)"))
    rb = None
    if breaks != "none":
        rb = [dict(bounds=["sat", "mon"])]
        if breaks == "us" and intraday:
            rb.append(dict(bounds=[20, 4] if prepost else [16, 9.5], pattern="hour"))
    return _style(fig, height, rb)


# ---------------------------------------------------------------------------------------------
# Liquidity map (Bookmap-style)
# ---------------------------------------------------------------------------------------------
HEAT = [[0.0, "rgba(37,99,235,0.00)"], [0.12, "rgba(37,99,235,0.22)"], [0.40, "rgba(14,165,233,0.55)"],
        [0.70, "rgba(245,158,11,0.80)"], [1.0, "rgba(220,38,38,0.95)"]]


def _tick_labels(idx: pd.DatetimeIndex, daily: bool, n: int = 8):
    pos = np.unique(np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int))
    multi_day = (idx[-1].normalize() != idx[0].normalize())
    fmt = "%b %d" if daily else ("%b %d %H:%M" if multi_day else "%H:%M")
    return list(pos), [idx[p].strftime(fmt) for p in pos]


def volume_heatmap_matrix(df: pd.DataFrame, bins: int = 70):
    """Spread each bar's volume evenly over the prices it traded between its low and high.
    Returns (matrix[price_bin, bar], bin_centres)."""
    lo, hi = float(df["Low"].min()), float(df["High"].max())
    pad = (hi - lo) * 0.03 or hi * 0.001
    edges = np.linspace(lo - pad, hi + pad, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    z = np.zeros((bins, len(df)))
    lows, highs, vols = df["Low"].to_numpy(float), df["High"].to_numpy(float), df["Volume"].fillna(0).to_numpy(float)
    for j in range(len(df)):
        a = int(np.clip(np.searchsorted(edges, lows[j], side="right") - 1, 0, bins - 1))
        b = int(np.clip(np.searchsorted(edges, highs[j], side="right") - 1, 0, bins - 1))
        z[a:b + 1, j] = vols[j] / (b - a + 1)
    return z, centres


def liquidity_map(df: pd.DataFrame, name: str = "", daily: bool = False, bins: int = 70, height: int = 470) -> go.Figure:
    """Heatmap of where trading happened (price vs time) with the price line and big-volume bubbles on top.
    This is *traded* volume from the bars, not resting orders (Yahoo has no order book)."""
    d = df.dropna(subset=["Close"])
    z, centres = volume_heatmap_matrix(d, bins)
    x = np.arange(len(d))
    zs = np.sqrt(z)                                    # compress so one huge bar doesn't wash everything out
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=zs, x=x, y=centres, colorscale=HEAT, showscale=False, hoverinfo="skip",
                             zsmooth=False))
    fig.add_trace(go.Scatter(x=x, y=d["Close"], mode="lines", name="Price", line=dict(color="#64748b", width=1.6),
                             customdata=[f"{t:%b %d %H:%M}" for t in d.index],
                             hovertemplate="%{customdata}<br>Close %{y:,.2f}<extra></extra>"))
    vol = d["Volume"].fillna(0)
    if vol.sum() > 0:
        base = vol.rolling(30, min_periods=5).median().replace(0, np.nan)
        rel = (vol / base).fillna(0)
        big = rel >= 2.5
        if big.any():
            up = (d["Close"] >= d["Open"]).to_numpy()
            sz = np.clip(np.sqrt(rel[big].to_numpy()) * 6, 8, 30)
            fig.add_trace(go.Scatter(
                x=x[big.to_numpy()], y=d["Close"][big], mode="markers", name="Big-volume bar",
                marker=dict(size=sz, color=[UP if u else DOWN for u in up[big.to_numpy()]], opacity=0.55,
                            line=dict(color="white", width=1)),
                customdata=np.c_[rel[big].to_numpy()], hovertemplate="Volume %{customdata[0]:.1f}x normal<extra></extra>"))
        poc = float(centres[int(np.argmax(z.sum(axis=1)))])
        fig.add_hline(y=poc, line=dict(color=BLUE, width=1, dash="dot"),
                      annotation_text=f"Most traded price {poc:,.2f}", annotation_position="top left",
                      annotation_font_size=11)
    tv, tt = _tick_labels(d.index, daily)
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=tt, showgrid=False, range=[-0.5, len(d) - 0.5])
    fig.update_yaxes(gridcolor=GRID, zeroline=False, range=[centres[0], centres[-1]])
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=34, b=8), hovermode="x",
                      title=dict(text=f"<b>{name} liquidity map</b>" if name else None, x=0.01, font=dict(size=14)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
                      xaxis_rangeslider_visible=False)
    return fig


def depth_map(snaps: list, name: str = "", bins: int = 60, height: int = 420) -> go.Figure:
    """Order-book depth over time. Each snapshot is {'t': Timestamp, 'bids': [[price, size], ...],
    'asks': [[price, size], ...]}; intensity = resting size (in dollars) at that price."""
    allp = np.concatenate([np.array(s["bids"])[:, 0] for s in snaps] + [np.array(s["asks"])[:, 0] for s in snaps])
    lo, hi = float(allp.min()), float(allp.max())
    edges = np.linspace(lo, hi, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    z = np.zeros((bins, len(snaps)))
    mid = []
    for j, s in enumerate(snaps):
        for side in ("bids", "asks"):
            arr = np.array(s[side], float)
            ix = np.clip(np.searchsorted(edges, arr[:, 0], side="right") - 1, 0, bins - 1)
            np.add.at(z[:, j], ix, arr[:, 0] * arr[:, 1])
        mid.append((float(s["bids"][0][0]) + float(s["asks"][0][0])) / 2)
    x = np.arange(len(snaps))
    fig = go.Figure(go.Heatmap(z=np.sqrt(z), x=x, y=centres, colorscale=HEAT, showscale=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=mid, mode="lines+markers" if len(snaps) < 40 else "lines", name="Mid price",
                             line=dict(color="#64748b", width=1.6), marker=dict(size=4),
                             customdata=[f"{s['t']:%H:%M:%S}" for s in snaps],
                             hovertemplate="%{customdata}<br>Mid %{y:,.2f}<extra></extra>"))
    n = len(snaps)
    pos = np.unique(np.linspace(0, n - 1, min(7, n)).astype(int))
    fig.update_xaxes(tickmode="array", tickvals=list(pos), ticktext=[f"{snaps[p]['t']:%H:%M:%S}" for p in pos],
                     showgrid=False, range=[-0.5, max(n - 0.5, 0.5)])
    fig.update_yaxes(gridcolor=GRID, zeroline=False, range=[lo, hi])
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=34, b=8), hovermode="x",
                      title=dict(text=f"<b>{name} order-book depth</b>" if name else None, x=0.01, font=dict(size=14)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
                      xaxis_rangeslider_visible=False)
    return fig


# ---------------------------------------------------------------------------------------------
# SMA 9 / SMA 20 crossover forecast + liquidity outlook
# ---------------------------------------------------------------------------------------------
def crossover_chart(df: pd.DataFrame, fc: dict, lf: dict | None, name: str = "", fast: int = 9, slow: int = 20,
                    daily: bool = False, tail: int = 70, height: int = 520) -> go.Figure:
    """Recent bars with both averages, their simulated continuation (dashed), the expected crossing window,
    and below it volume with the projected volume for the same bars."""
    d = df.dropna(subset=["Close"])
    f_all, s_all = d["Close"].rolling(fast).mean(), d["Close"].rolling(slow).mean()
    n = min(tail, len(d))
    h = len(fc["pf_med"])
    xh = np.arange(n)
    xf = np.arange(n - 1, n + h)                      # future x, starting at the last real bar so lines connect
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
    # price fan (10th to 90th percentile of simulated closes)
    fig.add_trace(go.Scatter(x=xf, y=np.r_[d["Close"].iloc[-1], fc["p90"]], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=xf, y=np.r_[d["Close"].iloc[-1], fc["p10"]], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(148,163,184,0.18)", name="Likely price range (10–90%)",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=xh, y=d["Close"].iloc[-n:], mode="lines", name="Close",
                             line=dict(color="#64748b", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=xh, y=f_all.iloc[-n:], mode="lines", name=f"SMA {fast}",
                             line=dict(color="#f59e0b", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=xh, y=s_all.iloc[-n:], mode="lines", name=f"SMA {slow}",
                             line=dict(color="#2563eb", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=xf, y=np.r_[f_all.iloc[-1], fc["pf_med"]], mode="lines", name=f"SMA {fast} (projected)",
                             line=dict(color="#f59e0b", width=2, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=xf, y=np.r_[s_all.iloc[-1], fc["ps_med"]], mode="lines", name=f"SMA {slow} (projected)",
                             line=dict(color="#2563eb", width=2, dash="dash")), row=1, col=1)
    if fc.get("median"):
        x0, x1 = n - 1 + fc["q25"], n - 1 + fc["q75"]
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(245,158,11,0.15)", line_width=0, row=1, col=1)
        fig.add_vline(x=n - 1 + fc["median"], line=dict(color="#dc2626" if fc["bias"] == "bearish" else "#16a34a",
                                                         width=1.5, dash="dot"), row=1, col=1,
                      annotation_text=f"{fc['kind']} (typical)", annotation_position="top", annotation_font_size=11)
    fig.add_vline(x=n - 1, line=dict(color="rgba(128,128,128,0.5)", width=1), row=1, col=1)

    # volume + projected volume
    vol = d["Volume"].fillna(0)
    if vol.sum() > 0:
        up = (d["Close"] >= d["Close"].shift(1)).iloc[-n:]
        fig.add_trace(go.Bar(x=xh, y=vol.iloc[-n:], name="Volume", marker_color=[UP if u else DOWN for u in up],
                             opacity=0.55), row=2, col=1)
        if lf and lf.get("ok"):
            m = min(h, len(lf["forecast"]))
            fig.add_trace(go.Bar(x=np.arange(n, n + m), y=lf["forecast"][:m], name="Volume (projected)",
                                 marker_color="rgba(14,165,233,0.65)"), row=2, col=1)
            fig.add_hline(y=lf["base"], line=dict(color="#64748b", width=1, dash="dot"), row=2, col=1,
                          annotation_text="last-20-bar average", annotation_position="top left", annotation_font_size=10)
    fmt = "%b %d" if daily else ("%b %d %H:%M" if d.index[-n].normalize() != d.index[-1].normalize() else "%H:%M")
    pos = list(np.unique(np.linspace(0, n - 1, 6).astype(int)))
    tv = pos + [n - 1 + k for k in range(5, h + 1, 5)]
    tt = [d.index[-n:][p].strftime(fmt) for p in pos] + [f"+{k}" for k in range(5, h + 1, 5)]
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=tt, showgrid=False, range=[-0.5, n + h - 0.5])
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=34, b=8), hovermode="x unified", bargap=0.1,
                      title=dict(text=f"<b>{name} SMA {fast}/{slow} crossover forecast</b>" if name else None,
                                 x=0.01, font=dict(size=14)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=11)),
                      xaxis_rangeslider_visible=False)
    return fig
