#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, time
import pandas as pd
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === Imports internes ===
from fetch_article_bodies import fetch_article_body
from attach_market_features import attach_features_to_df

# === Config ===
MODEL_DIR   = "./models/bert_v7_1_multi"
INPUT_CSV   = "live_raw.csv"           # news brutes (title, url, published…)
PRICES_CSV  = "btc_prices.csv"         # données de prix (si dispo)
OUTPUT_CSV  = "live_predictions.csv"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# === Chargement modèle ===
print(f"[INFO] Loading model from {MODEL_DIR} on {DEVICE}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()

# === Préparation news ===
def prepare_row(row: dict, prices_df=None):
    """Prépare une seule news pour le modèle."""
    body = row.get("body", "")
    if (not body) and row.get("url"):
        body = fetch_article_body(row["url"]) or ""

    title = str(row.get("title", ""))
    text = title + " " + body

    df_tmp = pd.DataFrame([{
        "event_time": pd.to_datetime(row.get("published") or datetime.utcnow(), utc=True),
        "title": title,
        "body": body
    }])

    if prices_df is not None:
        try:
            df_tmp = attach_features_to_df(df_tmp, prices_df)
        except Exception as e:
            print("[WARN] attach_features_to_df failed:", e)

    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    return enc, title, body

# === Inference ===
def predict(enc):
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return int(probs.argmax()), float(probs.max()), probs.tolist()

# === Pipeline complet ===
def process_news(row, prices_df=None):
    enc, title, body = prepare_row(row, prices_df)
    pred_label, pred_conf, all_probs = predict(enc)
    result = {
        "dt": datetime.utcnow().isoformat(),
        "title": title,
        "body": (body[:200] + "...") if len(body) > 200 else body,
        "pred_label": pred_label,
        "confidence": pred_conf,
        "probs": all_probs
    }
    return result

# === Boucle live (streaming / tail -f) ===
def run_live():
    print("[INFO] Live streaming pipeline started. Tail mode on:", INPUT_CSV)

    prices_df = None
    if os.path.exists(PRICES_CSV):
        prices_df = pd.read_csv(PRICES_CSV)
        prices_df["timestamp"] = pd.to_datetime(prices_df["timestamp"], errors="coerce", utc=True)

    # ouverture du fichier en mode tail
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        # sauter l’entête si CSV
        header = f.readline()
        if not os.path.exists(OUTPUT_CSV):
            with open(OUTPUT_CSV, "w", encoding="utf-8") as out:
                out.write("dt,title,body,pred_label,confidence,probs\n")

        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            try:
                # convertir en dict
                parts = line.strip().split(",", 2)  # suppose au moins title, url/body
                if len(parts) < 2:
                    continue
                row = {"title": parts[0], "body": parts[1] if len(parts) > 1 else "", "url": ""}
                result = process_news(row, prices_df)

                # Console
                print(f"[PRED] {result['dt']} | {result['title'][:60]}... "
                      f"=> label={result['pred_label']} conf={result['confidence']:.2f}")

                # Sauvegarde
                pd.DataFrame([result]).to_csv(
                    OUTPUT_CSV,
                    mode="a",
                    header=False,
                    index=False
                )
            except Exception as e:
                print("[ERROR live processing]", e)

if __name__ == "__main__":
    run_live()
