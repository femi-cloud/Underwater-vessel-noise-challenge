"""Train the two final models from the real South African backgrounds.

Usage:  python 02_train.py [--out models_retrained] [--skip-cnn]
Needs:  work/sa_windows.npz (from 01_build_windows.py)

GBM (v3): 40 000 simulated mixtures on training-site backgrounds (St Francis and Saldanha Bay
          held out), 100 relative features, 3 HistGradientBoosting regressors (seeds 0, 1, 2)
          averaged, plus a presence classifier for the evidence score. Fully deterministic:
          retraining reproduces the submitted predictions to floating-point precision.
CNN (v4): 25 000 mixtures on backgrounds from all recorders (cap 2 500 per recorder), passages
          reshaped by a random smooth channel response of up to 12 dB, 2 seeds, 20 epochs, CPU.
          PyTorch CPU training is seeded, but the background subset of the original run was drawn
          from a notebook-global generator, so a retrain gives an equivalent model, not identical
          weights. The submitted weights are provided in models/.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from common import (ROOT, SEED, VAL_SITES, build_set, cap_per_recorder, load_backgrounds,
                    make_channel_sampler, rmse, to_channels, train_cnn, window_features)


def peak_mb():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models_retrained")
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    import joblib

    X_bg, site_arr, rec_arr, _ = load_backgrounds()
    log = {}

    # ---------------- GBM v3
    t0 = time.perf_counter()
    rng_split = np.random.default_rng(SEED)                 # consumed in this order: train, then val
    is_val = np.isin(site_arr, VAL_SITES)
    train_idx = cap_per_recorder(np.where(~is_val)[0], 3000, rng_split, rec_arr)
    val_idx = cap_per_recorder(np.where(is_val)[0], 3000, rng_split, rec_arr)
    X_tr, y_tr = build_set(X_bg, train_idx, 40000, seed=1)
    X_va, y_va = build_set(X_bg, val_idx, 8000, seed=2)
    F_tr, F_va = window_features(X_tr), window_features(X_va)
    regs = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=s).fit(F_tr, y_tr)
            for s in (0, 1, 2)]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=SEED).fit(F_tr, (y_tr > 0).astype(int))
    for i, m in enumerate(regs):
        joblib.dump(m, out / f"model_share_v3_s{i}.joblib")
    joblib.dump(clf, out / "model_score_v3.joblib")
    p_va = np.clip(np.mean([m.predict(F_va) for m in regs], axis=0), 0, 1)
    log["gbm"] = {"train_windows": len(y_tr), "train_bg": len(train_idx), "val_bg": len(val_idx),
                  "heldout_site_val_score": round(1 - rmse(y_va, p_va), 4),
                  "train_seconds": round(time.perf_counter() - t0), "peak_mb": round(peak_mb())}
    print("GBM:", log["gbm"])

    # ---------------- CNN v4
    if not args.skip_cnn:
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        t0 = time.perf_counter()
        all_bg = cap_per_recorder(np.arange(len(X_bg)), 2500, np.random.default_rng(SEED + 777), rec_arr)
        Xf, yf = build_set(X_bg, all_bg, 25000, seed=777, passage_fn=make_channel_sampler(12))
        Cf = to_channels(Xf)
        for s in (0, 1):
            m = train_cnn(Cf, yf, seed=s)
            torch.save(m.state_dict(), out / f"cnn_final_seed{s}.pt")
        log["cnn"] = {"train_windows": len(yf), "train_seconds": round(time.perf_counter() - t0),
                      "peak_mb": round(peak_mb())}
        print("CNN:", log["cnn"])

    (out / "train_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
