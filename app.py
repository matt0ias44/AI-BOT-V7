# app.py — Dashboard live du bot (BTC)
# Dépendances :
#   pip install streamlit plotly pandas numpy requests pytz streamlit-autorefresh

import os
import json
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime
from pytz import timezone
from streamlit_autorefresh import st_autorefresh

# =========================
# Config générale & constantes "strat"
# =========================
TZ_PARIS = timezone("Europe/Paris")

PREDICTIONS_CSV = "live_predictions.csv"   # produit par live_inference.py
MODEL_DIR       = "./models/bert_v7_1_multi"
STATE_FILE      = "bot_state.json"         # <<< persistance (équity, position, trades, equity_curve)

# Binance REST (public)
BINANCE_PRICE_URL   = "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"
BINANCE_24H_URL     = "https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT"
BINANCE_KLINES_URL  = "https://api.binance.com/api/v3/klines"
BINANCE_EUR_URL     = "https://api.binance.com/api/v3/ticker/price?symbol=EURUSDT"

# Périodes possibles pour le graphe
INTERVALS = ["1m", "5m", "15m", "1h", "4h", "1d"]

# Refresh UI (secondes)
REFRESH_SEC = 5

# Paramètres "fixes" (plus de sliders)
STARTING_EQUITY_USD = 10_000.0
POSITION_SIZE_USD   = 1_000.0
FEE_BPS_ROUNDTRIP   = 2.0          # 0.02% approx
PROB_THRESHOLD      = 0.50         # si tu veux le respecter côté bot d'inférence

# TP/SL par défaut (si ton bot n’en écrit pas dans l’état)
TP_PCT = 0.015     # +1.5% de l'entrée
SL_PCT = 0.010     # -1.0% de l'entrée

# =========================
# Helpers & I/O
# =========================
def now_paris_str():
    return datetime.now(TZ_PARIS).strftime("%d/%m/%Y %H:%M:%S")

def load_json(path, default):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default

def save_json(path, data):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
    except Exception as e:
        print("[WARN] save_json failed:", e)

def load_state():
    # structure persistée
    default = {
        "starting_equity": STARTING_EQUITY_USD,
        "equity": STARTING_EQUITY_USD,
        "position": None,     # {side, entry, size, entry_ts, tp, sl}
        "trades": [],         # list dicts
        "equity_curve": [],   # [(ts_iso, equity)]
        "last_pred_id": None
    }
    state = load_json(STATE_FILE, default)
    # durcir types
    if "equity_curve" not in state: state["equity_curve"] = []
    if "trades" not in state: state["trades"] = []
    return state

def save_state(state):
    # limite taille equity_curve (session longue)
    if len(state.get("equity_curve", [])) > 10_000:
        state["equity_curve"] = state["equity_curve"][-10_000:]
    if len(state.get("trades", [])) > 2_000:
        state["trades"] = state["trades"][-2_000:]
    save_json(STATE_FILE, state)

def fetch_btc_ticker():
    """Prix BTC/USDT + conversion € (EURUSDT)."""
    try:
        pr  = requests.get(BINANCE_PRICE_URL, timeout=4).json()
        s24 = requests.get(BINANCE_24H_URL, timeout=4).json()
        eur = requests.get(BINANCE_EUR_URL,  timeout=4).json()
        usdt_eur = 1.0 / float(eur["price"])  # USD -> EUR (via USDT)

        return dict(
            price=float(pr["price"]),
            change_pct=float(s24["priceChangePercent"]),
            high=float(s24["highPrice"]),
            low=float(s24["lowPrice"]),
            volume=float(s24["volume"]),
            price_eur=float(pr["price"]) * usdt_eur,
            conv_usd_to_eur=usdt_eur
        )
    except Exception as e:
        return dict(price=None, change_pct=None, high=None, low=None, volume=None, price_eur=None, conv_usd_to_eur=None, error=str(e))

def fetch_klines(interval="1m", limit=300):
    """Récupère des chandeliers Binance."""
    params = {"symbol": "BTCUSDT", "interval": interval, "limit": limit}
    r = requests.get(BINANCE_KLINES_URL, params=params, timeout=6)
    r.raise_for_status()
    data = r.json()
    rows = []
    for k in data:
        rows.append({
            "open_time": datetime.fromtimestamp(k[0]/1000, tz=TZ_PARIS),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        })
    return pd.DataFrame(rows)

def load_predictions():
    if not os.path.exists(PREDICTIONS_CSV):
        return pd.DataFrame(columns=["datetime","title","prob_neg","prob_pos","prediction"])
    df = pd.read_csv(PREDICTIONS_CSV)
    for c in ["prob_neg","prob_pos"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def load_model_info():
    info = {}
    try:
        cfg_path = os.path.join(MODEL_DIR, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            info["model_type"]  = cfg.get("_name_or_path") or cfg.get("model_type") or "unknown"
            info["num_labels"]  = cfg.get("num_labels")
            info["hidden_size"] = cfg.get("hidden_size")
        ts_path = os.path.join(MODEL_DIR, "trainer_state.json")
        if os.path.exists(ts_path):
            with open(ts_path, "r", encoding="utf-8") as f:
                ts = json.load(f)
            info["best_metric"] = ts.get("best_metric")
            info["best_model_checkpoint"] = ts.get("best_model_checkpoint")
            if "log_history" in ts and ts["log_history"]:
                last = ts["log_history"][-1]
                info["last_log"] = {k: last[k] for k in last if isinstance(last[k], (int,float,str))}
    except Exception as e:
        info["error"] = str(e)
    return info

def kpi_block(label, value, help_text=None, color=None):
    if color is None:
        color = "white"
    st.markdown(
        f"""
        <div style="background:#111;border:1px solid #333;border-radius:10px;padding:10px 12px;margin-bottom:6px;">
          <div style="color:#bbb;font-size:12px;margin-bottom:4px;">{label}</div>
          <div style="color:{color};font-size:22px;font-weight:700;">{value}</div>
          {f'<div style="color:#777;font-size:11px;margin-top:3px;">{help_text}</div>' if help_text else ''}
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================
# Moteur "paper trading" (inchangé de ta base, mais persistant)
# =========================
def simulate_from_predictions(state, current_price, df_preds):
    """Même logique simple que ta base. Persistance vers state."""
    starting_equity = state["starting_equity"]
    fee_mult = 1.0 - (FEE_BPS_ROUNDTRIP / 10000.0)

    if df_preds.empty:
        if state["position"] and current_price:
            pos = state["position"]
            pnl = ((current_price - pos["entry"]) if pos["side"]=="long" else (pos["entry"] - current_price)) * (pos["size"]/pos["entry"])
            state["equity"] = starting_equity + pnl
        return

    df_preds = df_preds.copy()
    if "id" not in df_preds.columns:
        df_preds["id"] = df_preds.index.astype(str) + "|" + df_preds["datetime"].astype(str)

    for _, row in df_preds.tail(50).iterrows():
        rid = row["id"]
        state["last_pred_id"] = rid

        signal  = str(row.get("prediction","")).strip().lower()  # bullish/bearish
        probpos = float(row.get("prob_pos", np.nan))
        probneg = float(row.get("prob_neg", np.nan))

        # Si tu veux imposer le seuil localement (sinon laisse ton bot le faire)
        if signal == "bullish" and not np.isnan(probpos) and probpos < PROB_THRESHOLD:
            continue
        if signal == "bearish" and not np.isnan(probneg) and probneg < PROB_THRESHOLD:
            continue

        if not current_price:
            continue

        pos = state["position"]

        if pos is None:
            side  = "long" if signal == "bullish" else "short"
            size  = POSITION_SIZE_USD
            entry = current_price

            # TP/SL par défaut si le bot ne fournit rien
            if side == "long":
                tp = entry * (1.0 + TP_PCT)
                sl = entry * (1.0 - SL_PCT)
            else:
                tp = entry * (1.0 - TP_PCT)
                sl = entry * (1.0 + SL_PCT)

            state["position"] = dict(side=side, entry=entry, size=size, entry_ts=row["datetime"], tp=tp, sl=sl)
            state["equity"] *= fee_mult
            state["trades"].append({
                "time": row["datetime"], "action": f"OPEN {side.upper()}",
                "price": entry, "size_usd": size, "pnl": 0.0, "title": row.get("title","")
            })
        else:
            want = "long" if signal == "bullish" else "short"
            if pos["side"] != want:
                exit_price = current_price
                pnl = ((exit_price - pos["entry"]) if pos["side"]=="long" else (pos["entry"] - exit_price)) * (pos["size"]/pos["entry"])
                state["equity"] = state["equity"] + pnl
                state["equity"] *= fee_mult
                state["trades"].append({
                    "time": row["datetime"], "action": "CLOSE", "price": exit_price,
                    "size_usd": pos["size"], "pnl": pnl, "title": row.get("title","")
                })

                entry = current_price
                # nouveaux TP/SL
                if want == "long":
                    tp = entry * (1.0 + TP_PCT)
                    sl = entry * (1.0 - SL_PCT)
                else:
                    tp = entry * (1.0 - TP_PCT)
                    sl = entry * (1.0 + SL_PCT)

                state["position"] = dict(side=want, entry=entry, size=pos["size"], entry_ts=row["datetime"], tp=tp, sl=sl)
                state["equity"] *= fee_mult
                state["trades"].append({
                    "time": row["datetime"], "action": f"OPEN {want.upper()}",
                    "price": entry, "size_usd": pos["size"], "pnl": 0.0, "title": row.get("title","")
                })

    # Equity latent
    if state["position"] and current_price:
        pos = state["position"]
        pnl = ((current_price - pos["entry"]) if pos["side"]=="long" else (pos["entry"] - current_price)) * (pos["size"]/pos["entry"])
        state["equity"] = starting_equity + pnl

def add_trade_markers(fig, df_ohlc, trades, pos=None):
    """Ajoute marqueurs OPEN/CLOSE et niveaux TP/SL de la position courante."""
    if df_ohlc.empty:
        return

    x = pd.to_datetime(df_ohlc["open_time"], errors="coerce")
    x_naive = x.dt.tz_localize(None)

    # trades
    if trades:
        for t in trades[-40:]:
            try:
                ttime = pd.to_datetime(t["time"], errors="coerce")
                t_naive = ttime.tz_localize(None) if (ttime is not None and ttime.tzinfo) else ttime
                idx = (np.abs(x_naive - t_naive)).argmin()
                px  = df_ohlc.iloc[idx]["close"]
                color = "#16c784" if "OPEN LONG" in t["action"] else "#ea3943" if "OPEN SHORT" in t["action"] else "#cccccc"
                name  = t["action"]
                fig.add_trace(go.Scatter(
                    x=[df_ohlc.iloc[idx]["open_time"]], y=[px],
                    mode="markers+text",
                    marker=dict(size=10, symbol="triangle-up" if "OPEN" in name else "x", color=color),
                    text=[name], textposition="top center", name=name, showlegend=False
                ))
            except Exception as e:
                print("[WARN] add_trade_markers failed:", e)

    # TP/SL de la position courante
    if pos:
        tpline = pos.get("tp")
        slline = pos.get("sl")
        if tpline:
            fig.add_hline(y=tpline, line=dict(color="#2dd4bf", width=1.5, dash="dash"), annotation_text="TP", annotation_position="top right")
        if slline:
            fig.add_hline(y=slline, line=dict(color="#f43f5e", width=1.5, dash="dash"), annotation_text="SL", annotation_position="bottom right")

# =========================
# UI
# =========================
st.set_page_config(page_title="BTC Live Bot — Paper Trading", layout="wide")
st_autorefresh(interval=REFRESH_SEC * 1000, key="refresh")
st.title("🟢 BTC Live Bot — Paper Trading (Streamlit)")

# État persistant
state = load_state()

# Sidebar — infos modèle + maintenance
with st.sidebar:
    st.header("📦 Modèle")
    mi = load_model_info()
    if mi: st.json(mi)
    else:  st.info("Aucune info modèle trouvée.")

    st.markdown("---")
    if st.button("🗑️ Reset session (état)"):
        try:
            if os.path.exists(STATE_FILE): os.remove(STATE_FILE)
        except Exception: pass
        state = load_state()
        st.success("État réinitialisé (bot_state.json).")

# entête horodatage
st.caption(f"Dernière MAJ (Paris) : **{now_paris_str()}** — auto-refresh {REFRESH_SEC}s")

# Layout principal
top1, top2 = st.columns([1.6, 1.4], gap="large")

# === TOP1 : Graphique BTC (temps réel) avec sélecteur de période
with top1:
    st.subheader("BTC/USDT — Graphique en temps réel")
    interval = st.selectbox("Période", INTERVALS, index=INTERVALS.index("1m"))
    try:
        dfk = fetch_klines(interval=interval, limit=400 if interval in ("1m","5m") else 300)
    except Exception as e:
        st.error(f"Erreur klines Binance: {e}")
        dfk = pd.DataFrame(columns=["open_time","open","high","low","close","volume"])

    # prix live
    tkr = fetch_btc_ticker()
    price = tkr["price"]; pct = tkr["change_pct"]

    # Simuler à partir des predictions (et persister l'état)
    df_preds = load_predictions()
    simulate_from_predictions(state, price, df_preds)

    # equity curve persistante
    state["equity_curve"].append((datetime.now(TZ_PARIS).isoformat(), state["equity"]))
    save_state(state)

    if not dfk.empty:
        fig = go.Figure(data=[go.Candlestick(
            x=dfk["open_time"],
            open=dfk["open"], high=dfk["high"], low=dfk["low"], close=dfk["close"],
            name="BTC/USDT"
        )])
        # Conserver zoom/pan entre refresh
        fig.update_layout(
            height=520, margin=dict(l=10,r=10,t=30,b=10),
            template="plotly_dark", xaxis_rangeslider_visible=False,
            uirevision="btc_chart_lock"    # <<< clé de stabilité de l'état UI
        )
        # Marqueurs + TP/SL
        add_trade_markers(fig, dfk, state["trades"], state["position"])
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
    else:
        st.info("Graphique en attente de données…")

# === TOP2 : KPIs + News live

with top2:
    st.subheader("Prix & Stats 24h")
    if price:
        color = "#16c784" if (pct is not None and pct >= 0) else "#ea3943"
        kpi_block("Prix", f"{price:,.2f} $ | {price*0.85:,.2f} €", color=color, help_text=f"Maj {now_paris_str()}")
        if pct is not None:
            kpi_block("Perf 24h", f"{pct:+.2f} %", help_text=f"H:{tkr['high']:.0f}  L:{tkr['low']:.0f}")
        kpi_block("Volume 24h", f"{tkr['volume']:.2f}")
    else:
        st.error("Impossible de récupérer le prix Binance.")

    st.subheader("📰 News & Prédictions (live)")
    df_preds = load_predictions()

    if not df_preds.empty:
        # Conversion en datetime Paris
        dt_col = pd.to_datetime(df_preds["datetime"], errors="coerce", utc=True).dt.tz_convert(TZ_PARIS)
        dt_now = datetime.now(TZ_PARIS)

        # Ajout des colonnes si manquantes
        if "heure_paris" not in df_preds.columns:
            df_preds["heure_paris"] = dt_col.dt.strftime("%d/%m %H:%M:%S")
        if "il_y_a" not in df_preds.columns:
            df_preds["il_y_a"] = ((dt_now - dt_col).dt.total_seconds() // 60).astype(int).astype(str) + " min"
        if "url" not in df_preds.columns:
            df_preds["url"] = ""  # fallback si pas de colonne url

        # On sélectionne les colonnes utiles
        view = df_preds.tail(25).iloc[::-1][["heure_paris", "il_y_a", "prediction", "prob_pos", "prob_neg", "title", "url"]]

        def make_clickable(row):
            if row["url"]:
                return f"[{row['title']}]({row['url']})"
            return row["title"]

        view["title"] = view.apply(make_clickable, axis=1)

        def color_pred(val):
            v = str(val).lower()
            if "bull" in v: 
                return "background-color:#0f5132;color:#d1e7dd;font-weight:600;"
            if "bear" in v: 
                return "background-color:#842029;color:#f8d7da;font-weight:600;"
            return ""

        st.dataframe(
            view.style.applymap(color_pred, subset=["prediction"]),
            use_container_width=True, height=420
        )
    else:
        st.info("En attente de lignes dans live_predictions.csv …")



# === Bottom : Paper trading (PnL & journal) + Equity curve
bot1, bot2 = st.columns([1.1, 1.3], gap="large")

with bot1:
    st.subheader("🤖 Bot — PnL (fictif) & position (persistants)")
    eq = state["equity"]
    start_eq = state["starting_equity"]
    pnl_total = eq - start_eq
    pnl_pct   = (pnl_total / start_eq * 100.0) if start_eq else 0.0

    if state["position"]:
        pos = state["position"]
        kpi_block("Position", f"{pos['side'].upper()} @ {pos['entry']:.2f} $",
                  help_text=f"TP {pos.get('tp',0):.2f} — SL {pos.get('sl',0):.2f} — Notionnel {pos['size']:,.0f} $")
    else:
        kpi_block("Position", "Aucune", help_text="En attente d’un signal")

    kpi_block("Equity", f"{eq:,.2f} $", color="#e0e0ff", help_text=f"Start {start_eq:,.0f} $")
    kpi_block("PnL total", f"{pnl_total:+,.2f} $",
              color=("#16c784" if pnl_total>=0 else "#ea3943"), help_text=f"{pnl_pct:+.2f}%")

    st.markdown("**Derniers trades (persistants)**")
    if state["trades"]:
        trades_df = pd.DataFrame(state["trades"]).tail(20).iloc[::-1]
        st.dataframe(trades_df, use_container_width=True, height=320)
    else:
        st.info("Aucun trade pour l’instant.")

with bot2:
    st.subheader("Courbe d’equity (session, persistée)")
    eq_curve = state.get("equity_curve", [])
    if len(eq_curve) >= 2:
        ts_eq  = [pd.to_datetime(t).tz_convert(TZ_PARIS) if pd.to_datetime(t).tzinfo else pd.to_datetime(t).tz_localize(TZ_PARIS) for t,_ in eq_curve]
        eq_vals = [v for _,v in eq_curve]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=list(ts_eq), y=list(eq_vals), mode="lines", name="Equity"))
        fig2.update_layout(height=420, margin=dict(l=10,r=10,t=30,b=10), template="plotly_dark", uirevision="equity_lock")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("La courbe d’equity s’affichera après quelques rafraîchissements.")

st.caption("⚠️ Paper trading uniquement — pas un conseil en investissement.")
