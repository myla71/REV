
"""
Market Sentinel — version no zip
Application Streamlit pour scanner cryptos/actions, actualités et alertes.

Usage local :
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Déploiement simple :
    1) Créer un dépôt GitHub
    2) Ajouter streamlit_app.py et requirements.txt
    3) Déployer le dépôt sur Streamlit Community Cloud

Avertissement :
    Ceci n'est pas un conseil financier personnalisé.
    Aucun ordre réel n'est passé. Pas de levier, pas de CFD, pas d'options.
"""

from __future__ import annotations

import json
import math
import sqlite3
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus

import feedparser
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None


DB_PATH = Path("market_memory.sqlite3")

DEFAULT_UNIVERSE = [
    {"name": "Bitcoin", "ticker": "BTC-USD", "type": "crypto", "risk": "très élevé"},
    {"name": "Ethereum", "ticker": "ETH-USD", "type": "crypto", "risk": "très élevé"},
    {"name": "Solana", "ticker": "SOL-USD", "type": "crypto", "risk": "extrême"},
    {"name": "XRP", "ticker": "XRP-USD", "type": "crypto", "risk": "extrême"},
    {"name": "Avalanche", "ticker": "AVAX-USD", "type": "crypto", "risk": "extrême"},
    {"name": "Nasdaq-100 ETF", "ticker": "QQQ", "type": "etf", "risk": "élevé"},
    {"name": "S&P 500 ETF", "ticker": "SPY", "type": "etf", "risk": "modéré"},
    {"name": "Nvidia", "ticker": "NVDA", "type": "action", "risk": "très élevé"},
    {"name": "Amazon", "ticker": "AMZN", "type": "action", "risk": "élevé"},
    {"name": "Microsoft", "ticker": "MSFT", "type": "action", "risk": "élevé"},
    {"name": "Meta", "ticker": "META", "type": "action", "risk": "élevé"},
    {"name": "Apple", "ticker": "AAPL", "type": "action", "risk": "élevé"},
    {"name": "Micron", "ticker": "MU", "type": "action", "risk": "extrême"},
    {"name": "Take-Two", "ticker": "TTWO", "type": "action", "risk": "très élevé"},
    {"name": "Nike", "ticker": "NKE", "type": "action", "risk": "très élevé"},
    {"name": "FedEx", "ticker": "FDX", "type": "action", "risk": "élevé"},
    {"name": "AMD", "ticker": "AMD", "type": "action", "risk": "très élevé"},
    {"name": "Broadcom", "ticker": "AVGO", "type": "action", "risk": "très élevé"},
    {"name": "Tesla", "ticker": "TSLA", "type": "action", "risk": "extrême"},
]

DEFAULT_CATALYSTS = """# Format : ticker|date AAAA-MM-JJ|événement|impact
MU|2026-06-24|Résultats trimestriels Micron, très sensibles à la demande IA/HBM|élevé
TTWO|2026-06-25|Précommandes GTA VI / Rockstar, catalyseur commercial majeur|élevé
NKE|2026-06-30|Résultats Nike, pari de retournement risqué|élevé
FDX|2026-06-23|Résultats FedEx et lecture post-scission FedEx Freight|moyen
"""

POSITIVE_KEYWORDS = [
    "beat", "beats", "surprise", "record", "raises", "raised", "upgrade",
    "upgraded", "approval", "launch", "preorder", "pre-order", "partnership",
    "buyback", "strong demand", "guidance raised", "outperform", "inflows",
    "etf inflow", "rally", "profit rises", "revenue rises", "ai demand",
    "dépasse", "relève", "record", "partenariat", "précommande", "hausse",
]

NEGATIVE_KEYWORDS = [
    "miss", "misses", "cuts", "cut guidance", "warning", "delay", "delayed",
    "probe", "investigation", "lawsuit", "downgrade", "downgraded", "hack",
    "exploit", "outflows", "sec", "ban", "tariff", "war", "plunge", "falls",
    "weak demand", "margin pressure", "regulatory", "lawsuit", "rappel",
    "retard", "baisse", "enquête", "piratage", "attaque", "procès",
]


@dataclass
class AssetResult:
    name: str
    ticker: str
    asset_type: str
    risk: str
    price: float | None
    change_pct: float | None
    rsi: float | None
    ema20: float | None
    ema50: float | None
    macd_hist: float | None
    atr_pct: float | None
    volume_ratio: float | None
    news_score: int
    catalyst_score: int
    score: int
    decision: str
    amount_eur: int
    entry_zone: str
    invalidation: str
    reasons: list[str]
    headlines: list[str]
    alert: str | None


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_ts TEXT NOT NULL,
                capital REAL NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_ts TEXT NOT NULL,
                ticker TEXT NOT NULL,
                name TEXT NOT NULL,
                alert TEXT NOT NULL
            )
            """
        )


def save_scan(results: list[AssetResult], capital: float) -> None:
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    payload = json.dumps([r.__dict__ for r in results], ensure_ascii=False)
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO scans(scan_ts, capital, payload) VALUES (?, ?, ?)",
            (ts, float(capital), payload),
        )
        for r in results:
            if r.alert:
                con.execute(
                    "INSERT INTO alerts(scan_ts, ticker, name, alert) VALUES (?, ?, ?, ?)",
                    (ts, r.ticker, r.name, r.alert),
                )


def load_recent_scans(limit: int = 50) -> pd.DataFrame:
    init_db()
    rows: list[dict] = []
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            "SELECT scan_ts, payload FROM scans ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        for scan_ts, payload in cur.fetchall():
            try:
                assets = json.loads(payload)
            except Exception:
                continue
            for item in assets:
                rows.append(
                    {
                        "scan_ts": scan_ts,
                        "ticker": item.get("ticker"),
                        "score": item.get("score"),
                        "decision": item.get("decision"),
                        "price": item.get("price"),
                    }
                )
    return pd.DataFrame(rows)


@st.cache_data(ttl=60 * 20, show_spinner=False)
def load_history(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]

    wanted = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[wanted].dropna()
    return df


@st.cache_data(ttl=60 * 30, show_spinner=False)
def fetch_headlines(ticker: str, name: str, asset_type: str, max_items: int = 6) -> list[str]:
    if asset_type == "crypto":
        query = quote_plus(f"{name} crypto OR {ticker.replace('-USD', '')} crypto")
        url = f"https://news.google.com/rss/search?q={query}+when:3d&hl=fr&gl=FR&ceid=FR:fr"
    else:
        symbol = ticker.replace(".", "-")
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"

    feed = feedparser.parse(url)
    headlines: list[str] = []
    for entry in feed.entries[:max_items]:
        title = getattr(entry, "title", "")
        if title:
            headlines.append(str(title))
    return headlines


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "close" not in df.columns:
        return df

    out = df.copy()
    close = out["close"]

    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd - signal

    if {"high", "low", "close"}.issubset(out.columns):
        prev_close = out["close"].shift(1)
        tr = pd.concat(
            [
                out["high"] - out["low"],
                (out["high"] - prev_close).abs(),
                (out["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["atr"] = tr.rolling(14).mean()
        out["atr_pct"] = out["atr"] / out["close"] * 100
    else:
        out["atr_pct"] = np.nan

    if "volume" in out.columns:
        out["volume_ratio"] = out["volume"] / out["volume"].rolling(20).mean()
    else:
        out["volume_ratio"] = np.nan

    return out


def score_headlines(headlines: Iterable[str]) -> int:
    score = 0
    joined = " ".join(headlines).lower()
    for word in POSITIVE_KEYWORDS:
        if word in joined:
            score += 3
    for word in NEGATIVE_KEYWORDS:
        if word in joined:
            score -= 4
    return int(max(-18, min(18, score)))


def parse_catalysts(text: str) -> dict[str, list[dict]]:
    catalysts: dict[str, list[dict]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        ticker, date_str, event, impact = parts[:4]
        catalysts.setdefault(ticker.upper(), []).append(
            {"date": date_str, "event": event, "impact": impact}
        )
    return catalysts


def catalyst_score_for(ticker: str, catalysts: dict[str, list[dict]]) -> tuple[int, list[str]]:
    today = datetime.now().date()
    score = 0
    reasons: list[str] = []
    for event in catalysts.get(ticker.upper(), []):
        try:
            event_date = datetime.strptime(event["date"], "%Y-%m-%d").date()
        except ValueError:
            continue
        days = (event_date - today).days
        impact = event["impact"].lower()
        if -1 <= days <= 7:
            delta = 8 if "élev" in impact or "high" in impact else 5
            score += delta
            reasons.append(f"Catalyseur proche J{days:+d} : {event['event']}")
        elif 8 <= days <= 30:
            score += 3
            reasons.append(f"Catalyseur à venir : {event['event']}")
    return int(min(score, 12)), reasons


def classify(score: int, change_pct: float | None, alert: str | None) -> str:
    if alert:
        return "ÉVITER / ATTENDRE"
    if score >= 72:
        return "ACHETER AUJOURD’HUI"
    if score >= 58:
        return "SURVEILLER"
    return "ÉVITER / ATTENDRE"


def money_for(decision: str, risk: str, score: int, capital: float, catalyst_score: int) -> int:
    if decision != "ACHETER AUJOURD’HUI":
        return 0

    if risk == "extrême":
        pct = 0.04
    elif risk == "très élevé":
        pct = 0.06
    elif risk == "élevé":
        pct = 0.08
    else:
        pct = 0.10

    if score >= 82:
        pct += 0.02
    if catalyst_score >= 8:
        pct = min(pct, 0.06)

    return int(round(capital * pct / 5) * 5)


def make_entry_zone(price: float | None, atr_pct: float | None) -> str:
    if not price or math.isnan(price):
        return "Données indisponibles"
    spread = 0.015 if not atr_pct or math.isnan(atr_pct) else min(max(atr_pct / 100 * 0.55, 0.012), 0.06)
    low = price * (1 - spread)
    high = price * (1 + spread * 0.25)
    return f"{low:.2f} – {high:.2f}"


def make_invalidation(price: float | None, atr_pct: float | None, recent_low: float | None) -> str:
    if not price or math.isnan(price):
        return "Données indisponibles"
    atr_stop = 0.06 if not atr_pct or math.isnan(atr_pct) else min(max(atr_pct / 100 * 1.6, 0.04), 0.16)
    stop = price * (1 - atr_stop)
    if recent_low and not math.isnan(recent_low):
        stop = min(stop, recent_low * 0.985)
    return f"{stop:.2f}"


def detect_alert(name: str, ticker: str, asset_type: str, change_pct: float | None, df: pd.DataFrame) -> str | None:
    if change_pct is None or math.isnan(change_pct):
        return None

    if ticker in {"BTC-USD", "ETH-USD"} and change_pct <= -5:
        return f"{name} chute de {change_pct:.2f}% : seuil crypto majeur dépassé."
    if asset_type == "crypto" and change_pct <= -8:
        return f"{name} chute de {change_pct:.2f}% : seuil altcoin majeur dépassé."
    if ticker in {"QQQ", "SPY"} and change_pct <= -2:
        return f"{name} baisse de {change_pct:.2f}% : stress indice."
    if asset_type in {"action", "etf"} and change_pct <= -5:
        return f"{name} baisse de {change_pct:.2f}% : stress action/ETF."

    if len(df) >= 25:
        close = float(df["close"].iloc[-1])
        low20 = float(df["close"].tail(20).min())
        if close < low20 * 0.995:
            return f"{name} casse son plus bas 20 séances : support court terme rompu."

    return None


def analyze_asset(asset: dict, capital: float, catalysts: dict[str, list[dict]]) -> AssetResult:
    name = asset["name"]
    ticker = asset["ticker"]
    asset_type = asset["type"]
    risk = asset["risk"]

    df = load_history(ticker)
    headlines = fetch_headlines(ticker, name, asset_type)

    if df.empty or len(df) < 60:
        return AssetResult(
            name=name,
            ticker=ticker,
            asset_type=asset_type,
            risk=risk,
            price=None,
            change_pct=None,
            rsi=None,
            ema20=None,
            ema50=None,
            macd_hist=None,
            atr_pct=None,
            volume_ratio=None,
            news_score=score_headlines(headlines),
            catalyst_score=0,
            score=0,
            decision="DONNÉES INSUFFISANTES",
            amount_eur=0,
            entry_zone="Données indisponibles",
            invalidation="Données indisponibles",
            reasons=["Historique insuffisant ou source indisponible."],
            headlines=headlines,
            alert=None,
        )

    ind = compute_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    price = float(last["close"])
    change_pct = float((last["close"] / prev["close"] - 1) * 100)

    rsi = float(last.get("rsi", np.nan))
    ema20 = float(last.get("ema20", np.nan))
    ema50 = float(last.get("ema50", np.nan))
    macd_hist = float(last.get("macd_hist", np.nan))
    atr_pct = float(last.get("atr_pct", np.nan))
    volume_ratio = float(last.get("volume_ratio", np.nan))
    recent_low = float(ind["close"].tail(20).min())

    reasons: list[str] = []
    score = 50

    if price > ema20:
        score += 8
        reasons.append("Prix au-dessus de l’EMA 20 : dynamique courte positive.")
    else:
        score -= 6
        reasons.append("Prix sous l’EMA 20 : prudence à court terme.")

    if ema20 > ema50:
        score += 9
        reasons.append("EMA 20 au-dessus de l’EMA 50 : tendance intermédiaire favorable.")
    else:
        score -= 8
        reasons.append("EMA 20 sous l’EMA 50 : tendance intermédiaire défavorable.")

    if macd_hist > 0:
        score += 7
        reasons.append("MACD positif : momentum en amélioration.")
    else:
        score -= 5
        reasons.append("MACD négatif : momentum fragile.")

    if 45 <= rsi <= 65:
        score += 8
        reasons.append("RSI sain : hausse possible sans surachat excessif.")
    elif rsi > 75:
        score -= 12
        reasons.append("RSI très élevé : risque de poursuite trop tardive.")
    elif rsi < 35:
        score -= 6
        reasons.append("RSI faible : baisse encore dominante.")
    else:
        score += 1

    if not math.isnan(volume_ratio) and volume_ratio >= 1.25 and change_pct > 0:
        score += 5
        reasons.append("Volume supérieur à la moyenne sur séance positive.")
    elif not math.isnan(volume_ratio) and volume_ratio >= 1.5 and change_pct < 0:
        score -= 7
        reasons.append("Volume élevé sur baisse : signal de distribution.")

    n_score = score_headlines(headlines)
    score += n_score
    if n_score > 0:
        reasons.append("Actualités récentes globalement favorables.")
    elif n_score < 0:
        reasons.append("Actualités récentes défavorables ou risquées.")

    c_score, c_reasons = catalyst_score_for(ticker, catalysts)
    score += c_score
    reasons.extend(c_reasons)

    alert = detect_alert(name, ticker, asset_type, change_pct, ind)
    if alert:
        score -= 25
        reasons.append(alert)

    score = int(max(0, min(100, score)))
    decision = classify(score, change_pct, alert)
    amount = money_for(decision, risk, score, capital, c_score)

    return AssetResult(
        name=name,
        ticker=ticker,
        asset_type=asset_type,
        risk=risk,
        price=price,
        change_pct=change_pct,
        rsi=rsi,
        ema20=ema20,
        ema50=ema50,
        macd_hist=macd_hist,
        atr_pct=atr_pct,
        volume_ratio=volume_ratio,
        news_score=n_score,
        catalyst_score=c_score,
        score=score,
        decision=decision,
        amount_eur=amount,
        entry_zone=make_entry_zone(price, atr_pct),
        invalidation=make_invalidation(price, atr_pct, recent_low),
        reasons=reasons[:7],
        headlines=headlines,
        alert=alert,
    )


def result_table(results: list[AssetResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append(
            {
                "Décision": r.decision,
                "Actif": r.name,
                "Ticker": r.ticker,
                "Type": r.asset_type,
                "Prix": None if r.price is None else round(r.price, 2),
                "Var.": None if r.change_pct is None else f"{r.change_pct:+.2f}%",
                "Score": r.score,
                "Risque": r.risk,
                "Montant indicatif": f"{r.amount_eur} €" if r.amount_eur else "",
                "Zone d’entrée": r.entry_zone,
                "Invalidation": r.invalidation,
            }
        )
    return pd.DataFrame(rows)


def render_details(results: list[AssetResult]) -> None:
    for r in results:
        with st.expander(f"{r.name} ({r.ticker}) — score {r.score}/100"):
            cols = st.columns(4)
            cols[0].metric("Prix", "n/a" if r.price is None else f"{r.price:.2f}")
            cols[1].metric("Variation", "n/a" if r.change_pct is None else f"{r.change_pct:+.2f}%")
            cols[2].metric("RSI", "n/a" if r.rsi is None or math.isnan(r.rsi) else f"{r.rsi:.1f}")
            cols[3].metric("Montant", f"{r.amount_eur} €" if r.amount_eur else "0 €")

            if r.alert:
                st.error(r.alert)

            st.markdown("**Pourquoi :**")
            for reason in r.reasons:
                st.write(f"- {reason}")

            if r.headlines:
                st.markdown("**Actualités lues :**")
                for title in r.headlines[:5]:
                    st.write(f"- {title}")


def main() -> None:
    st.set_page_config(
        page_title="Market Sentinel",
        page_icon="📈",
        layout="wide",
    )

    init_db()

    st.title("Market Sentinel")
    st.caption("Scan crypto/actions + actualités + mémoire quotidienne. Aucun ordre réel n’est passé.")

    with st.sidebar:
        st.header("Paramètres")
        capital = st.number_input("Portefeuille de référence (€)", min_value=100, max_value=1_000_000, value=1000, step=100)
        aggressive = st.checkbox("Profil débutant offensif", value=True)
        autorefresh = st.checkbox("Rafraîchir toutes les heures quand l’onglet reste ouvert", value=False)

        tickers_default = ", ".join([a["ticker"] for a in DEFAULT_UNIVERSE])
        tickers_raw = st.text_area(
            "Tickers à suivre",
            value=tickers_default,
            help="Sépare les tickers par des virgules. Exemples : BTC-USD, ETH-USD, QQQ, NVDA, MU, TTWO.",
            height=110,
        )

        st.subheader("Catalyseurs manuels")
        catalysts_raw = st.text_area(
            "Événements",
            value=DEFAULT_CATALYSTS,
            help="Format : ticker|AAAA-MM-JJ|événement|impact",
            height=180,
        )

        st.caption("Le scoring d’actualité est simple : il lit les titres récents, pas le contenu intégral des articles.")

    if autorefresh and st_autorefresh:
        st_autorefresh(interval=60 * 60 * 1000, key="market_hourly_refresh")
    elif autorefresh and not st_autorefresh:
        st.warning("Installe streamlit-autorefresh pour activer l’actualisation automatique.")

    allowed = {a["ticker"]: a for a in DEFAULT_UNIVERSE}
    selected_tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    universe: list[dict] = []
    for ticker in selected_tickers:
        if ticker in allowed:
            universe.append(allowed[ticker])
        else:
            asset_type = "crypto" if ticker.endswith("-USD") else "action"
            universe.append({"name": ticker, "ticker": ticker, "type": asset_type, "risk": "très élevé"})

    catalysts = parse_catalysts(catalysts_raw)

    run = st.button("Scanner maintenant", type="primary", use_container_width=True)
    if "last_results" not in st.session_state:
        st.session_state.last_results = None

    if run or st.session_state.last_results is None:
        progress = st.progress(0)
        results: list[AssetResult] = []
        for i, asset in enumerate(universe):
            with st.spinner(f"Analyse de {asset['name']} ({asset['ticker']})..."):
                try:
                    results.append(analyze_asset(asset, float(capital), catalysts))
                except Exception as exc:
                    results.append(
                        AssetResult(
                            name=asset["name"],
                            ticker=asset["ticker"],
                            asset_type=asset["type"],
                            risk=asset["risk"],
                            price=None,
                            change_pct=None,
                            rsi=None,
                            ema20=None,
                            ema50=None,
                            macd_hist=None,
                            atr_pct=None,
                            volume_ratio=None,
                            news_score=0,
                            catalyst_score=0,
                            score=0,
                            decision="ERREUR",
                            amount_eur=0,
                            entry_zone="n/a",
                            invalidation="n/a",
                            reasons=[f"Erreur de lecture : {exc}"],
                            headlines=[],
                            alert=None,
                        )
                    )
            progress.progress((i + 1) / max(1, len(universe)))

        results = sorted(results, key=lambda x: x.score, reverse=True)
        save_scan(results, float(capital))
        st.session_state.last_results = results

    results = st.session_state.last_results or []
    table = result_table(results)

    alerts = [r for r in results if r.alert]
    buy = [r for r in results if r.decision == "ACHETER AUJOURD’HUI"]
    watch = [r for r in results if r.decision == "SURVEILLER"]
    avoid = [r for r in results if r.decision == "ÉVITER / ATTENDRE"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("À acheter", len(buy))
    col2.metric("À surveiller", len(watch))
    col3.metric("À éviter", len(avoid))
    col4.metric("Alertes", len(alerts))

    if alerts:
        st.error("Alertes détectées")
        for a in alerts:
            st.write(f"**{a.name} ({a.ticker})** — {a.alert}")

    st.subheader("Acheter aujourd’hui")
    st.dataframe(table[table["Décision"] == "ACHETER AUJOURD’HUI"], use_container_width=True, hide_index=True)

    st.subheader("Surveiller")
    st.dataframe(table[table["Décision"] == "SURVEILLER"], use_container_width=True, hide_index=True)

    st.subheader("Éviter / attendre")
    st.dataframe(table[table["Décision"].isin(["ÉVITER / ATTENDRE", "DONNÉES INSUFFISANTES", "ERREUR"])], use_container_width=True, hide_index=True)

    st.download_button(
        "Télécharger le scan en CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"market-sentinel-scan-{datetime.now().date()}.csv",
        mime="text/csv",
    )

    st.subheader("Détails par actif")
    render_details(results)

    st.subheader("Mémoire")
    hist = load_recent_scans(80)
    if hist.empty:
        st.info("La mémoire se remplira après plusieurs scans.")
    else:
        hist["scan_ts"] = pd.to_datetime(hist["scan_ts"])
        avg = hist.groupby("scan_ts")["score"].mean().sort_index()
        st.line_chart(avg)
        st.dataframe(hist.sort_values("scan_ts", ascending=False).head(40), use_container_width=True, hide_index=True)

    with st.expander("Règles de prudence intégrées"):
        st.write(
            textwrap.dedent(
                """
                - Pas de levier, pas de CFD, pas d’options.
                - Montants indicatifs volontairement faibles sur actifs très volatils.
                - Un catalyseur proche augmente l’intérêt, mais limite aussi la taille de position.
                - Une alerte de stress transforme automatiquement l’actif en “éviter / attendre”.
                - Les données gratuites peuvent être retardées, incomplètes ou temporairement indisponibles.
                """
            ).strip()
        )


if __name__ == "__main__":
    main()
