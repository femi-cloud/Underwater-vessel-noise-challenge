"""Inference only: trained weights in models/ -> submission CSV.

Usage:  python 03_predict.py
Writes outputs/submission_final.csv (GBM v3) plus the CNN and GBM+CNN ablation files, and
reports runtime and peak memory. Nothing is fitted on the test windows.
"""
import json
import time

import numpy as np
import pandas as pd
import psutil

from common import DATA_DIR, MODEL_DIR, OUT_DIR, load_test, predict_final


def peak_mb():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1e6      # peak working set on Windows, RSS elsewhere


def write_submission(ids, share, score, path, sample):
    by_id = pd.DataFrame({"ID": ids, "share_added_vessel": share, "score_added_vessel": score})
    sub = sample[["ID"]].merge(by_id, on="ID", how="left")
    assert sub.columns.tolist() == ["ID", "share_added_vessel", "score_added_vessel"]
    assert len(sub) == len(sample) and sub["ID"].is_unique
    v = sub[["share_added_vessel", "score_added_vessel"]].to_numpy(dtype=float)
    assert np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all()
    sub.to_csv(path, index=False)
    return sub


def main():
    OUT_DIR.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    ids, X = load_test()
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"ID": str})
    share, score, parts = predict_final(X)
    t_inf = time.perf_counter() - t0

    final = write_submission(ids, share, score, OUT_DIR / "submission_final.csv", sample)
    write_submission(ids, parts["gbm"], score, OUT_DIR / "submission_gbm_v3.csv", sample)
    write_submission(ids, parts["blend"], score, OUT_DIR / "submission_blend_gbm_cnn.csv", sample)
    write_submission(ids, parts["cnn"], parts["cnn"], OUT_DIR / "submission_cnn_v4.csv", sample)

    # Reproduction check against the files that were scored on the leaderboard (if present)
    checks = {}
    for name, ref, col in (("gbm_v3", "submission_v3_grid_fixed.csv", parts["gbm"]),
                           ("cnn_v4", "submission_v4_cnn.csv", parts["cnn"]),
                           ("blend", "submission_v10_blend_gbm_cnn.csv", parts["blend"])):
        f = DATA_DIR / ref
        if f.exists():
            r = pd.read_csv(f, dtype={"ID": str}).set_index("ID").loc[ids, "share_added_vessel"].to_numpy()
            checks[name] = float(np.abs(r - col).max())
    size_mb = sum(p.stat().st_size for p in MODEL_DIR.iterdir()) / 1e6

    report = {"n_test": int(len(ids)), "inference_seconds": round(t_inf, 1), "peak_memory_mb": round(peak_mb()),
              "model_dir_mb": round(size_mb, 2), "max_abs_diff_vs_scored_files": checks,
              "final_share_mean": float(final["share_added_vessel"].mean()),
              "final_share_std": float(final["share_added_vessel"].std())}
    (OUT_DIR / "inference_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
