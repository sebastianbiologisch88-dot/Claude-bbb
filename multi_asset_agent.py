#!/usr/bin/env python3
"""
Multi-Asset-Momentum-Agent (PROBELAUF, nur virtuelles Geld)

Idee (bewährt, bewusst einfach): Trendfolge + Risikogewichtung
  1. Universum: ETFs (Aktien Welt/USA/Europa/Schwellenländer, Anleihen, Gold,
     Rohstoffe, Immobilien), einige Einzelaktien und Krypto.
  2. Score = Durchschnitt der Rendite über 1/3/6/12 Monate.
  3. Nur kaufen, wenn Score > 0 UND Kurs über der 200-Tage-Linie (Trendfilter).
  4. Die besten TOP_N Anlagen, gewichtet nach 1/Volatilität (ruhige Werte mehr).
  5. Grenzen: max. 30 % pro Anlage, max. 15 % Krypto gesamt, min. 5 % Cash.
  6. Umschichten 1x pro Monat; dazwischen nur Ausstieg bei Trendbruch.
  7. Kosten und Schlupf werden realistisch abgezogen. Notbremse unter 200 EUR.

Aufruf:
  python multi_asset_agent.py              # Tageslauf (Probelauf)
  python multi_asset_agent.py --backtest   # Rückrechnung über ~11 Jahre
"""
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

STATE_FILE = "state_multi.json"

# ==========================================
# EINSTELLUNGEN
# ==========================================
START_CASH_EUR = 300.0
CIRCUIT_BREAKER_EUR = 200.0     # darunter: alles verkaufen und stoppen
TOP_N = 5
MAX_WEIGHT = 0.30
MAX_CRYPTO = 0.15
MIN_CASH = 0.05
TREND_DAYS = 200
VOL_DAYS = 60
REBALANCE_BAND = 0.05           # nur nachjustieren bei > 5 Prozentpunkten Abweichung
MIN_TRADE_EUR = 25.0
COST = {"ETF": 0.0010, "Aktie": 0.0010, "Krypto": 0.0015}  # pro Handel (Gebühr + Schlupf)
LOOKBACKS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}

# Ticker (Yahoo Finance): (Name, Klasse, Währung)
UNIVERSE = {
    "ACWI": ("Welt-Aktien", "ETF", "USD"),
    "SPY": ("S&P 500", "ETF", "USD"),
    "QQQ": ("Nasdaq 100", "ETF", "USD"),
    "EFA": ("Industrieländer ex USA", "ETF", "USD"),
    "EEM": ("Schwellenländer", "ETF", "USD"),
    "VNQ": ("Immobilien", "ETF", "USD"),
    "IEF": ("US-Anleihen 7-10J", "ETF", "USD"),
    "TLT": ("US-Anleihen 20J+", "ETF", "USD"),
    "GLD": ("Gold", "ETF", "USD"),
    "DBC": ("Rohstoffe", "ETF", "USD"),
    "AAPL": ("Apple", "Aktie", "USD"),
    "MSFT": ("Microsoft", "Aktie", "USD"),
    "NVDA": ("Nvidia", "Aktie", "USD"),
    "AMZN": ("Amazon", "Aktie", "USD"),
    "GOOGL": ("Alphabet", "Aktie", "USD"),
    "META": ("Meta", "Aktie", "USD"),
    "BTC-EUR": ("Bitcoin", "Krypto", "EUR"),
    "ETH-EUR": ("Ethereum", "Krypto", "EUR"),
    "SOL-EUR": ("Solana", "Krypto", "EUR"),
}
KIND = {t: v[1] for t, v in UNIVERSE.items()}
NAME = {t: v[0] for t, v in UNIVERSE.items()}


# ==========================================
# DATEN
# ==========================================
def load_prices(years):
    """Tagesschlusskurse in EUR, nur Handelstage Mo-Fr, nur abgeschlossene Tage."""
    import yfinance as yf

    tickers = list(UNIVERSE) + ["EURUSD=X"]
    raw = yf.download(tickers, period=f"{years}y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column",
                      threads=False)["Close"]
    df = raw.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.sort_index()
    fx = df.pop("EURUSD=X").ffill()
    for t, (_, _, cur) in UNIVERSE.items():
        if t in df.columns and cur == "USD":
            df[t] = df[t] / fx
    df = df.ffill(limit=5)
    df = df[df.index.day_of_week < 5]
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    df = df[df.index < today]          # heutigen, unfertigen Tag verwerfen
    return df.dropna(how="all")


# ==========================================
# STRATEGIE (reine Funktionen, ohne Blick in die Zukunft)
# ==========================================
def analyse(prices):
    rows = {}
    last_day = prices.index[-1]
    for t in prices.columns:
        s = prices[t].dropna()
        if len(s) < 253 or s.index[-1] < last_day - pd.Timedelta(days=7):
            continue
        last = float(s.iloc[-1])
        rets = {k: last / float(s.iloc[-1 - n]) - 1.0 for k, n in LOOKBACKS.items()}
        rows[t] = {
            **rets,
            "score": float(np.mean(list(rets.values()))),
            "price": last,
            "sma": float(s.iloc[-TREND_DAYS:].mean()),
            "vol": float(s.pct_change().iloc[-VOL_DAYS:].std() * math.sqrt(252)),
        }
    if not rows:
        return pd.DataFrame(), []
    tbl = pd.DataFrame.from_dict(rows, orient="index")
    tbl["trend"] = tbl["price"] > tbl["sma"]
    eligible = list(tbl.index[(tbl["score"] > 0) & tbl["trend"]])
    return tbl, eligible


def build_targets(tbl, eligible):
    if not eligible:
        return {}
    picks = tbl.loc[eligible].sort_values("score", ascending=False).head(TOP_N)
    inv = 1.0 / picks["vol"].clip(lower=0.05)
    w = (inv / inv.sum() * (1.0 - MIN_CASH)).to_dict()
    w = {t: min(x, MAX_WEIGHT) for t, x in w.items()}
    crypto = [t for t in w if KIND[t] == "Krypto"]
    cs = sum(w[t] for t in crypto)
    if cs > MAX_CRYPTO:
        for t in crypto:
            w[t] *= MAX_CRYPTO / cs
    return w


def equity_of(cash, pos, px):
    return cash + sum(u * px[t] for t, u in pos.items() if t in px and not np.isnan(px[t]))


def execute(cash, pos, px, targets, why):
    """Setzt Zielgewichte um (erst verkaufen, dann kaufen). Gibt cash, pos, trades zurück."""
    pos = dict(pos)
    eq = equity_of(cash, pos, px)
    trades = []
    names = set(targets) | {t for t, u in pos.items() if u > 1e-12}
    order = sorted(names, key=lambda t: targets.get(t, 0.0) * eq - pos.get(t, 0.0) * px.get(t, 0.0))
    for t in order:
        p = px.get(t)
        if p is None or np.isnan(p):
            continue
        cur = pos.get(t, 0.0) * p
        tgt = targets.get(t, 0.0) * eq
        diff = tgt - cur
        is_exit = tgt == 0.0 and cur > 0.0
        if not is_exit:
            if cur > 0 and tgt > 0 and abs(diff) < REBALANCE_BAND * eq:
                continue
            if abs(diff) < MIN_TRADE_EUR:
                continue
        c = COST[KIND[t]]
        if diff < 0:
            units = pos[t] if is_exit else min(pos[t], -diff / p)
            eur = units * p * (1 - c)
            cash += eur
            pos[t] -= units
            trades.append({"side": "VERKAUF", "t": t, "eur": round(eur, 2), "why": why.get(t, "")})
        else:
            spend = min(diff, cash)
            if spend < MIN_TRADE_EUR:
                continue
            pos[t] = pos.get(t, 0.0) + spend / (p * (1 + c))
            cash -= spend
            trades.append({"side": "KAUF", "t": t, "eur": round(spend, 2), "why": why.get(t, "")})
    pos = {t: u for t, u in pos.items() if u > 1e-12}
    return cash, pos, trades


def step(cash, pos, fill_px, sig_prices, rebalance_due):
    """Eine Entscheidung: Signal aus sig_prices, Ausführung zu fill_px."""
    tbl, eligible = analyse(sig_prices)
    held = [t for t, u in pos.items() if u > 1e-12]
    exits = [t for t in held if t not in eligible]
    info = {"tbl": tbl, "eligible": eligible, "targets": {}, "mode": "Kein Handel nötig"}
    if not rebalance_due and not exits:
        return cash, pos, [], info

    eq = equity_of(cash, pos, fill_px)
    why = {}
    if rebalance_due:
        targets = build_targets(tbl, eligible)
        info["mode"] = "Monatliche Umschichtung"
        ranked = list(tbl.loc[eligible].sort_values("score", ascending=False).index) if eligible else []
        for t in set(targets) | set(held):
            if t in targets:
                rk = ranked.index(t) + 1 if t in ranked else 0
                why[t] = f"Rang {rk}, Score {tbl.loc[t, 'score'] * 100:+.0f} %, Ziel {targets[t] * 100:.0f} %"
            elif t not in eligible:
                why[t] = "Trendbruch oder negatives Momentum"
            else:
                why[t] = f"nicht mehr in den Top {TOP_N}"
    else:
        targets = {t: pos[t] * fill_px[t] / eq for t in held if t in eligible and t in fill_px}
        info["mode"] = "Zwischenausstieg bei Trendbruch"
        for t in exits:
            why[t] = "Kurs unter 200-Tage-Linie oder negatives Momentum"
    info["targets"] = targets
    cash, pos, trades = execute(cash, pos, fill_px, targets, why)
    return cash, pos, trades, info


# ==========================================
# BACKTEST
# ==========================================
def metrics(series):
    s = series.dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    r = s.pct_change().dropna()
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * math.sqrt(252)
    dd = (s / s.cummax() - 1).min()
    sharpe = (r.mean() * 252) / vol if vol > 0 else float("nan")
    return cagr, vol, dd, sharpe


def backtest_once(prices, label):
    cash, pos = 10000.0, {}
    eq_hist, last_month, n_trades = [], None, 0
    idx = prices.index
    for i in range(260, len(idx)):
        px = prices.iloc[i].to_dict()
        month = f"{idx[i]:%Y-%m}"
        due = month != last_month
        c, p, trades, _ = step(cash, pos, px, prices.iloc[:i], due)
        cash, pos = c, p
        if due:
            last_month = month
        n_trades += len(trades)
        eq_hist.append((idx[i], equity_of(cash, pos, px)))
    s = pd.Series(dict(eq_hist))
    return s, n_trades


def run_backtest():
    prices = load_prices(12)
    print("=== BACKTEST (Rückrechnung, KEINE Garantie für die Zukunft) ===")
    print(f"Zeitraum Daten: {prices.index[0]:%Y-%m-%d} bis {prices.index[-1]:%Y-%m-%d}")
    results = {}
    results["Agent (alle Anlagen)"], n1 = backtest_once(prices, "alle")
    ohne = [t for t in prices.columns if KIND.get(t) != "Aktie"]
    results["Agent (ohne Einzelaktien)"], n2 = backtest_once(prices[ohne], "ohne")
    start = results["Agent (alle Anlagen)"].index[0]
    base = prices.loc[start:]
    if "ACWI" in base and not np.isnan(base["ACWI"].iloc[0]):
        results["Nur Welt-Aktien (ACWI)"] = base["ACWI"] / base["ACWI"].iloc[0] * 10000
    if "ACWI" in base and "IEF" in base:
        a = base["ACWI"] / base["ACWI"].iloc[0]
        b = base["IEF"] / base["IEF"].iloc[0]
        results["60/40 Welt/Anleihen"] = (0.6 * a + 0.4 * b) * 10000
    if {"BTC-EUR", "ETH-EUR"} <= set(base.columns) and base[["BTC-EUR", "ETH-EUR"]].iloc[0].notna().all():
        a = base["BTC-EUR"] / base["BTC-EUR"].iloc[0]
        b = base["ETH-EUR"] / base["ETH-EUR"].iloc[0]
        results["Krypto 70/30 BTC/ETH"] = (0.7 * a + 0.3 * b) * 10000
    print(f"\n{'Strategie':28s} {'Rendite/J':>9s} {'Schwank.':>8s} {'MaxVerl.':>9s} {'Sharpe':>6s}")
    for name, s in results.items():
        cagr, vol, dd, sh = metrics(s)
        print(f"{name:28s} {cagr * 100:+8.1f}% {vol * 100:7.1f}% {dd * 100:8.1f}% {sh:6.2f}")
    print(f"\nHandelsvorgänge: alle Anlagen {n1}, ohne Einzelaktien {n2}")
    print("\nWICHTIG:")
    print("- Einzelaktien sind die heutigen Gewinner (Survivorship Bias): die Variante")
    print("  'ohne Einzelaktien' ist ehrlicher.")
    print("- Kosten/Schlupf sind eingerechnet, Steuern nicht.")
    print("- Vergangenheit sagt nichts sicher über die Zukunft voraus.")


# ==========================================
# ZUSTAND
# ==========================================
def init_state(prices):
    last = prices.iloc[-1]
    bench = {}
    if "ACWI" in last and not np.isnan(last["ACWI"]):
        bench["ACWI"] = START_CASH_EUR / float(last["ACWI"])
    if "BTC-EUR" in last and "ETH-EUR" in last and last[["BTC-EUR", "ETH-EUR"]].notna().all():
        bench["BTC-EUR"] = START_CASH_EUR * 0.7 / float(last["BTC-EUR"])
        bench["ETH-EUR"] = START_CASH_EUR * 0.3 / float(last["ETH-EUR"])
    return {
        "start_date": f"{prices.index[-1]:%Y-%m-%d}",
        "start_eur": START_CASH_EUR,
        "cash_eur": START_CASH_EUR,
        "positions": {},
        "benchmark": bench,
        "last_data_date": None,
        "last_rebalance_month": None,
        "halted": False,
        "history": [],
        "trade_log": [],
    }


def load_state(prices):
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f), False
    return init_state(prices), True


def save_state(state):
    state["history"] = state["history"][-500:]
    state["trade_log"] = state["trade_log"][-60:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# ==========================================
# TAGESLAUF
# ==========================================
def run():
    prices = load_prices(3)
    state, is_new = load_state(prices)
    data_date = prices.index[-1]
    ds = f"{data_date:%Y-%m-%d}"
    fill_px = prices.iloc[-1].to_dict()
    sig_prices = prices.iloc[:-1]            # Signal nur aus Daten bis gestern
    events, mode = [], "Keine neuen Marktdaten, kein Handel"

    cash, pos = state["cash_eur"], state["positions"]
    new_day = state["last_data_date"] != ds

    if new_day and not state["halted"]:
        eq_now = equity_of(cash, pos, fill_px)
        if eq_now < CIRCUIT_BREAKER_EUR:
            why = {t: "Notbremse" for t in pos}
            cash, pos, trades = execute(cash, pos, fill_px, {}, why)
            state["halted"] = True
            mode = f"NOTBREMSE: Depot unter {CIRCUIT_BREAKER_EUR:.0f} EUR, alles verkauft, Agent gestoppt"
            info = {"tbl": analyse(sig_prices)[0], "eligible": [], "targets": {}}
        else:
            month = f"{data_date:%Y-%m}"
            due = state["last_rebalance_month"] != month
            cash, pos, trades, info = step(cash, pos, fill_px, sig_prices, due)
            mode = info["mode"]
            if due:
                state["last_rebalance_month"] = month
        for tr in trades:
            events.append(f"{tr['side']} {NAME[tr['t']]} ({tr['t']}) für {tr['eur']:.2f} EUR - {tr['why']}")
            state["trade_log"].append({"date": ds, **tr})
        state["last_data_date"] = ds
    else:
        tbl, elig = analyse(sig_prices)
        info = {"tbl": tbl, "eligible": elig, "targets": {}}
        if state["halted"]:
            mode = "Agent ist gestoppt (Notbremse). Zum Neustart state_multi.json löschen."

    total = equity_of(cash, pos, fill_px)
    state["cash_eur"], state["positions"] = round(cash, 6), pos

    # Benchmarks
    bench_vals = {}
    b = state["benchmark"]
    if "ACWI" in b and not np.isnan(fill_px.get("ACWI", np.nan)):
        bench_vals["Nur Welt-Aktien (ACWI)"] = b["ACWI"] * fill_px["ACWI"]
    if "BTC-EUR" in b and "ETH-EUR" in b:
        bench_vals["Krypto 70/30 BTC/ETH"] = b["BTC-EUR"] * fill_px["BTC-EUR"] + b["ETH-EUR"] * fill_px["ETH-EUR"]

    hist = [h for h in state["history"] if h[0] != ds]
    hist.append([ds, round(total, 2)])
    state["history"] = hist
    peak = max(h[1] for h in hist)
    max_dd = min((h[1] / max(x[1] for x in hist[: i + 1]) - 1) for i, h in enumerate(hist))
    save_state(state)

    # ---------- Bericht ----------
    tbl, elig = info["tbl"], info["eligible"]
    days = (data_date - pd.Timestamp(state["start_date"])).days
    print("=== Multi-Asset-Momentum-Agent (PROBELAUF, virtuelles Geld) ===")
    print(f"Kurse vom {ds} | {days} Tage seit Start ({state['start_date']})")
    if is_new:
        print(f"Neu gestartet mit virtuellen {START_CASH_EUR:.2f} EUR")
    if len(tbl):
        up = int(tbl["trend"].sum())
        print(f"Marktlage: {up} von {len(tbl)} Anlagen im Aufwärtstrend, {len(elig)} kaufbar")
    missing = [t for t in UNIVERSE if t not in tbl.index]
    if missing:
        print(f"Keine/zu wenig Daten für: {', '.join(missing)}")

    if len(tbl):
        tg = info.get("targets", {})
        print("\nRangliste (Score = Ø Rendite 1/3/6/12 Monate):")
        print(" #  Anlage    Score   12M  Trend  Ziel  Bestand")
        order = tbl.sort_values("score", ascending=False)
        for rk, (t, r) in enumerate(order.iterrows(), 1):
            if rk > 12 and t not in pos:
                continue
            held = f"{pos[t] * fill_px[t]:6.0f}" if t in pos else "     -"
            tw = f"{tg[t] * 100:3.0f}%" if t in tg else "   -"
            print(f"{rk:2d}  {t:8s} {r['score'] * 100:+5.0f}% {r['12M'] * 100:+4.0f}%  "
                  f"{'ja ' if r['trend'] else 'nein'}   {tw}  {held}")

    print(f"\nEntscheidung: {mode}")
    for ev in events:
        print(f"  - {ev}")
    if not events:
        print("  - Heute keine Käufe/Verkäufe")

    print(f"\nDepotwert: {total:.2f} EUR (Start {state['start_eur']:.2f}, "
          f"{(total / state['start_eur'] - 1) * 100:+.2f} %)")
    print(f"Cash: {cash:.2f} EUR | größter Rückgang bisher: {max_dd * 100:.1f} % | Höchststand {peak:.2f} EUR")
    for name, v in bench_vals.items():
        print(f"Vergleich {name}: {v:.2f} EUR")
    if pos:
        print("Positionen:")
        for t, u in pos.items():
            print(f"  {NAME[t]} ({t}): {u:.5f} Stück = {u * fill_px[t]:.2f} EUR")
    print("\nHinweis: Probelauf mit Annahmen (Teilstücke handelbar, Kosten 0,1-0,15 % je Handel).")


if __name__ == "__main__":
    if "--backtest" in sys.argv:
        run_backtest()
    else:
        run()
