"""Real South African backgrounds: station parquet files -> clean 15-minute windows.

Usage:  python 01_build_windows.py
Input:  ../South_African_Real_Acoustics/acoustics/*.parquet and ../Test.csv (band names only)
Output: work/sa_windows.npz with X (N, 15, 25) dB, site, recorder, t0 (export clock, ns)

Cleaning (no acoustic content is filtered, natural vessel passages stay in):
  * keep MinRes rows with qc_duration_ge55 and qc_25band_finite, drop flat sentinel rows (-156.5 dB);
  * drop the first minute of each continuous run for recorders with a start-up artefact (> 3 dB);
  * split runs of consecutive 1-minute rows into non-overlapping 15-minute windows.
"""
import numpy as np
import pandas as pd

from common import DATA_DIR, ROOT


def main():
    sa_dir = DATA_DIR / "South_African_Real_Acoustics"
    test_cols = pd.read_csv(DATA_DIR / "Test.csv", nrows=1).columns[1:26]
    common_cols = [c.split("_", 1)[1] for c in test_cols]            # e.g. TOL_31.6 ... TOL_7943.3

    files = sorted((sa_dir / "acoustics").glob("*.parquet"))
    sa = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    sa["t"] = pd.to_datetime(sa["t"])
    print("rows:", len(sa), "| stations:", sa["site"].nunique())

    lin = 10.0 ** (sa[common_cols].to_numpy(dtype=np.float64) / 10.0)
    sa["total_db"] = 10 * np.log10(lin.sum(axis=1))
    del lin
    sa = sa.sort_values(["site", "recorder", "t"]).reset_index(drop=True)
    sa["gap_min"] = (sa.groupby(["site", "recorder"])["t"].diff().dt.total_seconds() / 60).round()

    vals = sa[common_cols].to_numpy(dtype=np.float32)
    sentinel = np.ptp(vals, axis=1) == 0
    sa["good"] = (sa["file_kind"] == "MinRes") & sa["qc_duration_ge55"] & sa["qc_25band_finite"] & ~sentinel

    def make_runs(mask_col):
        prev_ok = sa.groupby(["site", "recorder"])[mask_col].shift(1, fill_value=False)
        cont = sa[mask_col] & prev_ok & (sa["gap_min"] == 1)
        rid = (sa[mask_col] & ~cont).cumsum()
        rid[~sa[mask_col]] = -1
        return rid

    # Start-up artefact: first minute of a run vs the median of the next five
    sa["run_id"] = make_runs("good")
    gg = sa.loc[sa["run_id"] >= 0, ["site", "recorder", "run_id", "total_db"]].copy()
    gg["pos"] = gg.groupby("run_id").cumcount()
    gg["run_len"] = gg.groupby("run_id")["pos"].transform("size")
    sub = gg[(gg["run_len"] >= 6) & (gg["pos"] < 6)]
    first_db = sub[sub["pos"] == 0].set_index("run_id")["total_db"]
    next_db = sub[sub["pos"] >= 1].groupby("run_id")["total_db"].median()
    excess = (first_db - next_db).dropna()
    meta = sub[sub["pos"] == 0].set_index("run_id")[["site", "recorder"]].loc[excess.index]
    rec_excess = excess.groupby([meta["site"], meta["recorder"]]).median()
    artifact_recs = list(rec_excess[rec_excess > 3].index)
    print("recorders with a start-up artefact (first minute dropped):", len(artifact_recs))

    in_art = pd.MultiIndex.from_frame(gg[["site", "recorder"]]).isin(artifact_recs)
    drop_idx = gg.index[(gg["pos"] == 0).to_numpy() & in_art]
    sa["good2"] = sa["good"]
    sa.loc[drop_idx, "good2"] = False

    sa["run_id"] = make_runs("good2")
    g = sa[sa["run_id"] >= 0].copy()
    g["pos"] = g.groupby("run_id").cumcount()
    g["chunk"] = g["pos"] // 15
    agg = g.groupby(["run_id", "chunk"]).agg(site=("site", "first"), recorder=("recorder", "first"),
                                              t0=("t", "first"), n=("total_db", "size"))
    agg = agg[agg["n"] == 15].copy()

    run_pos = g.groupby("run_id").indices
    g_vals = g[common_cols].to_numpy(dtype=np.float32)
    X = np.stack([g_vals[run_pos[r][c * 15:(c + 1) * 15]] for (r, c) in agg.index])

    out = ROOT / "work"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "sa_windows.npz", X=X, site=agg["site"].to_numpy(),
                        recorder=agg["recorder"].to_numpy(), t0=agg["t0"].astype("int64").to_numpy())
    print("windows:", X.shape, "->", out / "sa_windows.npz")
    print(agg.groupby(["site", "recorder"]).size().rename("windows").to_string())


if __name__ == "__main__":
    main()
