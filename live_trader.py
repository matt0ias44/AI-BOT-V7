#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_trader.py
- Surveille live_predictions.csv (alimenté par bridge_inference.py)
- Lit le prix BTC le plus récent via un fichier pipe `price_pipe.csv` (2 colonnes: ts, price)
- Transforme les prédictions en signaux (seuils + hysteresis + cooldown)
- Maintient un état de paper-trading et met à jour bot_state.json
- Le JSON est écrit exactement au format que ton dashboard lit déjà.
"""

import os, time, json, math, csv
from datetime import datetime, timezone
import pandas as pd

PRED_FILE   = "live_predictions.csv"  # écrit par bridge_inference.py
PRICE_FILE  = "price_pipe.csv"        # à tenir à jour par ton flux prix live: "ts,price"
STATE_FILE  = "bot_state.json"        # lu par ton dashboard Streamlit
REFRESH_SEC = 2

# --- Config stratégie (à ajuster) ---
CONF_OPEN   = 0.62       # proba min pour ouvrir
CONF_CLOSE  = 0.55       # si proba retombe sous ce seuil => close
MIN_COOLDOWN_SEC = 60    # anti-surtrading entre 2 actions
POSITION_USD      = 1000 # taille nominale
TAKE_PROFIT_PCT   = 1.5  # TP distance (%)
STOP_LOSS_PCT     = 1.0  # SL distance (%)

LABELS = ["bearish","neutral","bullish"]

# ---------- helpers ----------
def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat()

def read_last_price():
    """Retourne dernier prix (float) lu dans PRICE_FILE, sinon None."""
    try:
        with open(PRICE_FILE, "r", newline="", encoding="utf-8") as f:
            last = None
            for row in csv.reader(f):
                # on garde la dernière ligne valide
                if len(row) >= 2:
                    try:
                        last = float(row[1])
                    except:
                        pass
            return last
    except FileNotFoundError:
        return None

def init_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    # état vierge (conforme à ton dashboard)
    return {
        "starting_equity": 10000.0,
        "equity": 10000.0,
        "position": None,   # ou dict comme ci-dessous quand ouvert
        "trades": [],
        "equity_curve": [[now_iso(), 10000.0]],
    }

def save_state(state):
    # garde la courbe “légère”
    if len(state["equity_curve"]) > 2000:
        state["equity_curve"] = state["equity_curve"][-2000:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def latest_predictions(n=30):
    if not os.path.exists(PRED_FILE):
        return pd.DataFrame(columns=["datetime","title","url","prediction","prob_bear","prob_neut","prob_bull"])
    try:
        df = pd.read_csv(PRED_FILE)
        # sécurité sur colonnes
        for c in ["datetime","title","url","prediction","prob_bear","prob_neut","prob_bull"]:
            if c not in df.columns:
                df[c] = None
        return df.tail(n)
    except Exception:
        return pd.DataFrame(columns=["datetime","title","url","prediction","prob_bear","prob_neut","prob_bull"])

def close_position(state, price, reason="CLOSE"):
    pos = state["position"]
    if not pos:
        return
    side = pos["side"]
    entry = float(pos["entry"])
    size  = float(pos["size"])
    # pnl $ approximatif (directionnelle)
    direction = -1.0 if side == "short" else 1.0
    pnl = direction * (price - entry) * (size / max(entry, 1e-9))

    state["equity"] = float(state["equity"]) + pnl
    state["trades"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": reason if reason.startswith("CLOSE") else f"CLOSE {side.upper()}",
        "price": round(price, 2),
        "size_usd": size,
        "pnl": round(pnl, 2),
        "title": pos.get("title", "")
    })
    state["position"] = None

def open_position(state, side, price, title):
    tp = price * (1 - TAKE_PROFIT_PCT/100.0) if side == "short" else price * (1 + TAKE_PROFIT_PCT/100.0)
    sl = price * (1 + STOP_LOSS_PCT/100.0)  if side == "short" else price * (1 - STOP_LOSS_PCT/100.0)

    state["position"] = {
        "side": side,                # "short" | "long"
        "entry": float(price),
        "size": float(POSITION_USD),
        "entry_ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tp": float(tp),
        "sl": float(sl),
        "title": title[:120]
    }
    state["trades"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": f"OPEN {side.upper()}",
        "price": round(price, 2),
        "size_usd": float(POSITION_USD),
        "pnl": 0.0,
        "title": title[:120]
    })

# ---------- boucle principale ----------
def main():
    print("[LIVE] trader démarré. Surveille predictions & prix…")
    state = init_state()
    last_action_ts = 0.0
    last_seen_sig  = set()  # évite double-prise sur même news

    while True:
        time.sleep(REFRESH_SEC)

        price = read_last_price()
        if price is None:
            # pas de prix => on met juste à jour la courbe
            state["equity_curve"].append([now_iso(), state["equity"]])
            save_state(state)
            continue

        # gestion TP/SL si position ouverte
        if state["position"]:
            pos = state["position"]
            side = pos["side"]
            if (side == "long"  and (price >= pos["tp"] or price <= pos["sl"])) \
               or (side == "short" and (price <= pos["tp"] or price >= pos["sl"])):
                close_position(state, price, reason="CLOSE TP/SL")

        # lit les dernières prédictions
        df = latest_predictions()
        if not df.empty:
            row = df.iloc[-1]
            sig = f'{row.get("datetime","")}|{row.get("title","")}'
            if sig not in last_seen_sig:
                last_seen_sig.add(sig)
                pred = str(row.get("prediction","neutral"))
                pb = float(row.get("prob_bear", 0) or 0)
                pn = float(row.get("prob_neut", 0) or 0)
                pu = float(row.get("prob_bull", 0) or 0)

                conf = {"bearish": pb, "neutral": pn, "bullish": pu}.get(pred, 0.0)
                now_s = time.time()

                # Hysteresis + cooldown
                if now_s - last_action_ts >= MIN_COOLDOWN_SEC:
                    if state["position"] is None:
                        if pred == "bullish" and conf >= CONF_OPEN:
                            open_position(state, "long",  price, row.get("title",""))
                            last_action_ts = now_s
                        elif pred == "bearish" and conf >= CONF_OPEN:
                            open_position(state, "short", price, row.get("title",""))
                            last_action_ts = now_s
                    else:
                        # position ouverte => conditions de fermeture
                        if pred == "neutral" and conf >= CONF_CLOSE:
                            close_position(state, price, reason="CLOSE by NEUTRAL")
                            last_action_ts = now_s
                        else:
                            # inversion forte autorisée
                            if state["position"]["side"] == "long" and pred == "bearish" and conf >= CONF_OPEN:
                                close_position(state, price, reason="CLOSE LONG→flip")
                                open_position(state, "short", price, row.get("title",""))
                                last_action_ts = now_s
                            elif state["position"]["side"] == "short" and pred == "bullish" and conf >= CONF_OPEN:
                                close_position(state, price, reason="CLOSE SHORT→flip")
                                open_position(state, "long", price, row.get("title",""))
                                last_action_ts = now_s

        # append equity curve (mark-to-market simplifié)
        if state["position"]:
            pos = state["position"]
            side = pos["side"]
            entry = pos["entry"]
            size  = pos["size"]
            direction = -1.0 if side == "short" else 1.0
            unrealized = direction * (price - entry) * (size / max(entry, 1e-9))
            mark_equity = state["equity"] + unrealized
        else:
            mark_equity = state["equity"]

        state["equity_curve"].append([now_iso(), float(mark_equity)])
        save_state(state)

if __name__ == "__main__":
    main()
