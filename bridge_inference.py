#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bridge inference:
- Lit en continu le fichier live_raw.csv (alimenté par rss_to_csv.js + flux BTC).
- Charge ton modèle MultiModalHead (3 classes).
- Prédit bearish/neutral/bullish + magnitude.
- Écrit les résultats dans bot_state.json pour affichage.
"""

import os, time, json, math, traceback
import pandas as pd
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "./models/bert_v7_1_multi"
INPUT_CSV = "live_raw.csv"
STATE_FILE = "bot_state.json"

LABELS = ["bearish", "neutral", "bullish"]

# =========================
# MODELE CUSTOM
# =========================
class MultiModalHead(nn.Module):
    def __init__(self, model_name: str, feat_dim: int, hidden_drop=0.2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name, use_safetensors=True)
        H = self.backbone.config.hidden_size
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, H),
            nn.GELU(),
            nn.Dropout(hidden_drop),
            nn.Linear(H, H),
            nn.GELU()
        )
        self.fuse = nn.Sequential(
            nn.Linear(H + H, H),
            nn.GELU(),
            nn.Dropout(hidden_drop)
        )
        self.dir30 = nn.Linear(H, 3)
        self.dir60 = nn.Linear(H, 3)
        self.dir120 = nn.Linear(H, 3)
        self.mag30 = nn.Linear(H, 1)
        self.mag60 = nn.Linear(H, 1)
        self.mag120 = nn.Linear(H, 1)

    def forward(self, input_ids, attention_mask, feats):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:,0]
        f = self.feat_mlp(feats)
        z = self.fuse(torch.cat([cls, f], dim=-1))
        o_dir30 = self.dir30(z)
        o_dir60 = self.dir60(z)
        o_dir120 = self.dir120(z)
        o_mag30 = self.mag30(z).squeeze(-1)
        o_mag60 = self.mag60(z).squeeze(-1)
        o_mag120 = self.mag120(z).squeeze(-1)
        return (o_dir30,o_dir60,o_dir120),(o_mag30,o_mag60,o_mag120)

# =========================
# UTILS
# =========================
def load_model_and_assets(model_dir: str, device=DEVICE):
    with open(os.path.join(model_dir,"feature_norm.json"),"r") as f:
        feat_norm = json.load(f)
    feat_cols = list(feat_norm.keys())
    feat_dim = len(feat_cols)

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)

    model = MultiModalHead(model_name=model_dir, feat_dim=feat_dim).to(device)
    sd_path = os.path.join(model_dir,"multimodal_heads.pt")
    model.load_state_dict(torch.load(sd_path, map_location=device))
    model.eval()

    return model, tok, feat_norm, feat_cols

def apply_norm(feat_vec: dict, norm: dict, feat_cols: list):
    X = []
    for c in feat_cols:
        v = feat_vec.get(c, np.nan)
        mu = norm[c]["mean"]; sd = norm[c]["std"]
        if math.isnan(v): v = mu
        X.append((v - mu)/sd)
    return np.array(X, dtype=np.float32)

# =========================
# MAIN LOOP
# =========================
def run_bridge():
    print(f"[INFO] Loading model from {MODEL_DIR}")
    model, tok, feat_norm, feat_cols = load_model_and_assets(MODEL_DIR, DEVICE)

    last_seen = 0
    print("[INFO] Bridge inference started. Watching", INPUT_CSV, "...")

    while True:
        try:
            if not os.path.exists(INPUT_CSV):
                time.sleep(2)
                continue

            df = pd.read_csv(INPUT_CSV)
            if df.empty:
                time.sleep(2)
                continue

            # on prend la dernière ligne seulement
            row = df.iloc[-1]
            if row.name == last_seen:
                time.sleep(2)
                continue
            last_seen = row.name

            text = str(row.get("title","")) + " " + str(row.get("body",""))
            feats = {}
            for c in feat_cols:
                if c in row: feats[c] = row[c]

            # features
            Xf = apply_norm(feats, feat_norm, feat_cols)
            Xf_t = torch.tensor(Xf, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            # texte
            enc = tok([text], truncation=True, padding="max_length", max_length=256, return_tensors="pt")
            ids = enc["input_ids"].to(DEVICE)
            mask = enc["attention_mask"].to(DEVICE)

            with torch.no_grad():
                (o30,o60,o120),(g30,g60,g120) = model(ids, mask, Xf_t)

            # ici par défaut on prend horizon=60
            logits = o60
            mag_pred = float(g60.detach().cpu().numpy().reshape(-1)[0])

            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().reshape(-1)
            pred_idx = int(probs.argmax())
            label = LABELS[pred_idx]

            result = {
                "time": str(row.get("time") or ""),
                "title": row.get("title",""),
                "body": row.get("body",""),
                "prediction": label,
                "prob_bear": float(probs[0]),
                "prob_neut": float(probs[1]),
                "prob_bull": float(probs[2]),
                "mag_pred": mag_pred
            }

            with open(STATE_FILE,"w",encoding="utf-8") as f:
                json.dump(result, f, indent=2)

            print(f"[PRED] {label} | bear={probs[0]:.2f} neut={probs[1]:.2f} bull={probs[2]:.2f} mag={mag_pred:.4f}")

        except Exception as e:
            print("[ERROR]", e)
            traceback.print_exc()
            time.sleep(5)

        time.sleep(2)

if __name__ == "__main__":
    run_bridge()
