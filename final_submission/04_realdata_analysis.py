"""Evidence for the write-up: hold-out evaluation, controls, real-data pressure maps, failure cases.

Usage:  python 04_realdata_analysis.py [--quick]
Needs:  work/sa_windows.npz, models/ (submitted weights), ../South_African_Real_Acoustics/stations.csv
Writes: outputs/figures/*.png, outputs/tables/*.csv, outputs/analysis.json

Nothing here touches the test windows except the descriptive comparison of the input
distributions in section 5 (no fitting, no tuning).
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import label as cc_label
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from common import (BAND_CENTRES, DATA_DIR, OUT_DIR, SEED, build_set, cap_per_recorder, feature_family,
                    load_backgrounds, load_cnn, load_test, make_example, predict_cnn, rmse, sample_bump,
                    to_channels, total_db, train_cnn, window_features, MODEL_DIR)

FIG, TAB = OUT_DIR / "figures", OUT_DIR / "tables"
N_JOBS = max(1, (os.cpu_count() or 2) - 2)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "figure.dpi": 150})


def par_features(X, chunk=3000):
    parts = Parallel(n_jobs=N_JOBS)(delayed(window_features)(X[i:i + chunk]) for i in range(0, len(X), chunk))
    return pd.concat(parts, ignore_index=True)


def floor_excess(X, q=0.25):
    """Simple acoustic baseline: energy above each band's q-quantile over minutes, as a share of the window."""
    lin = 10 ** (X.astype(np.float64) / 10)
    fl = np.nanquantile(lin, q, axis=1)
    return np.nansum(np.clip(lin - fl[:, None, :], 0, None), axis=(1, 2)) / np.nansum(lin, axis=(1, 2))


def par_floor(X, chunk=3000):
    return np.concatenate(Parallel(n_jobs=N_JOBS)(delayed(floor_excess)(X[i:i + chunk]) for i in range(0, len(X), chunk)))


def macro_rmse(y, p, bins=(-0.001, 0.0, 0.01, 0.05, 0.15, 0.4, 1.0)):
    cut = pd.cut(y, list(bins))
    return float(np.mean([rmse(y[cut == c], p[cut == c]) for c in cut.categories if (cut == c).sum() > 0]))


def to_datetime(t0):
    t0 = np.asarray(t0, dtype=np.int64)
    unit = "ms" if t0.max() < 1e14 else ("us" if t0.max() < 1e17 else "ns")
    return pd.to_datetime(t0, unit=unit)


def day_block_ci(vals, days, n_boot=500, seed=0):
    """Mean with a 95% bootstrap interval resampling whole days (windows of one day are dependent)."""
    d = pd.DataFrame({"v": vals, "d": days}).groupby("d")["v"].agg(["sum", "count"])
    s, c = d["sum"].to_numpy(), d["count"].to_numpy()
    out = {"mean": s.sum() / c.sum(), "lo": np.nan, "hi": np.nan, "n_win": int(c.sum()), "n_days": len(d)}
    if len(d) >= 3:
        idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
        b = s[idx].sum(1) / c[idx].sum(1)
        out["lo"], out["hi"] = np.quantile(b, [0.025, 0.975])
    return out


# =========================================================================== 1. hold-out CV
def holdout_cv(X_bg, rec_arr, n_tr, n_va, cnn_fold0):
    rec_order = pd.Series(rec_arr).value_counts().index
    rec_fold = {r: i % 5 for i, r in enumerate(rec_order)}
    win_fold = np.array([rec_fold[r] for r in rec_arr])
    folds_desc = {k: sorted(r for r, f in rec_fold.items() if f == k) for k in range(5)}
    rows, bin_rows = [], []
    for k in range(5):
        t0 = time.time()
        rng = np.random.default_rng(1000 + k)
        tr_bg = cap_per_recorder(np.where(win_fold != k)[0], 2500, rng, rec_arr)
        va_bg = cap_per_recorder(np.where(win_fold == k)[0], 2500, rng, rec_arr)
        Xt, yt = build_set(X_bg, tr_bg, n_tr, seed=100 + k)
        Xv, yv = build_set(X_bg, va_bg, n_va, seed=200 + k)
        Ft, Fv = par_features(Xt), par_features(Xv)
        Ft["total_db"], Fv["total_db"] = total_db(Xt), total_db(Xv)
        allc = [c for c in Ft.columns if c != "total_db"]
        fam = pd.Series({c: feature_family(c) for c in allc})
        settings = {
            "GBM, all 100 features": allc,
            "ablation: without spec": [c for c in allc if fam[c] != "spec"],
            "ablation: without band_dyn": [c for c in allc if fam[c] != "band_dyn"],
            "ablation: without time_freq_change": [c for c in allc if fam[c] != "time_freq_change"],
            "ablation: without share_floor + excess_spec": [c for c in allc if fam[c] not in ("share_floor", "excess_spec")],
            "ablation: spectral shape only (spec)": [c for c in allc if fam[c] == "spec"],
            "ablation: temporal only (minute_rank, dyn_db)": [c for c in allc if fam[c] in ("minute_rank", "dyn_db")],
            "baseline: received energy (GBM on total dB)": ["total_db"],
        }
        preds = {}
        for name, cols in settings.items():
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0).fit(Ft[cols], yt)
            preds[name] = np.clip(m.predict(Fv[cols]), 0, 1)
        preds["baseline: excess over band floor (no learning)"] = Fv["share_floor_q0.25"].to_numpy()
        preds["constant: train mean"] = np.full_like(yv, yt.mean())
        preds["constant: zero"] = np.zeros_like(yv)
        if cnn_fold0 and k == 0:
            import torch
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            cnn = train_cnn(to_channels(Xt), yt, seed=0)
            preds["CNN (fold 0 only)"] = np.clip(predict_cnn(cnn, to_channels(Xv)), 0, 1)
            preds["GBM + CNN average (fold 0 only)"] = 0.5 * preds["CNN (fold 0 only)"] + 0.5 * preds["GBM, all 100 features"]
        for name, p in preds.items():
            rows.append({"fold": k, "model": name, "score": 1 - rmse(yv, p), "rmse": rmse(yv, p),
                         "macro_rmse": macro_rmse(yv, p), "n_val": len(yv)})
        cut = pd.cut(yv, [-0.001, 0.0, 0.01, 0.05, 0.15, 0.4, 1.0])
        for name in ("GBM, all 100 features", "baseline: excess over band floor (no learning)", "GBM + CNN average (fold 0 only)"):
            if name in preds:
                for c in cut.categories:
                    s = cut == c
                    bin_rows.append({"fold": k, "model": name, "bin": str(c), "n": int(s.sum()),
                                     "rmse": rmse(yv[s], preds[name][s]), "bias": float((preds[name][s] - yv[s]).mean())})
        print(f"CV fold {k}: {time.time() - t0:.0f}s, val recorders {folds_desc[k]}", flush=True)
    cv = pd.DataFrame(rows)
    return cv, pd.DataFrame(bin_rows), folds_desc


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller CV sets, no CNN fold")
    ap.add_argument("--resume", action="store_true", help="reuse saved CV tables and cached real-window predictions")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    import joblib
    res = {}
    T0 = time.time()

    X_bg, site_arr, rec_arr, t0 = load_backgrounds()
    tt = to_datetime(t0)
    print("backgrounds:", X_bg.shape, "| time range", tt.min(), tt.max(), flush=True)

    # ---- 1. synthetic hold-out evaluation on unseen recorders
    n_tr, n_va = (4000, 1500) if args.quick else (12000, 4000)
    if args.resume and (TAB / "cv_by_fold.csv").exists():
        cv = pd.read_csv(TAB / "cv_by_fold.csv")
        rec_order = pd.Series(rec_arr).value_counts().index
        folds_desc = {k: sorted(r for i, r in enumerate(rec_order) if i % 5 == k) for k in range(5)}
        print("resume: CV tables reloaded", flush=True)
    else:
        cv, cv_bins, folds_desc = holdout_cv(X_bg, rec_arr, n_tr, n_va, cnn_fold0=not args.quick)
        cv.to_csv(TAB / "cv_by_fold.csv", index=False)
        cv_bins.to_csv(TAB / "cv_by_share_bin.csv", index=False)
    summ = cv.groupby("model").agg(score_mean=("score", "mean"), score_std=("score", "std"),
                                   macro_rmse_mean=("macro_rmse", "mean"), folds=("fold", "nunique")).sort_values("score_mean", ascending=False)
    summ.to_csv(TAB / "cv_summary.csv")
    print(summ.round(4).to_string(), flush=True)
    res["cv_summary"] = summ.round(4).reset_index().to_dict(orient="records")
    res["cv_folds"] = {str(k): v for k, v in folds_desc.items()}
    res["cv_sizes"] = {"train_mixtures_per_fold": n_tr, "val_mixtures_per_fold": n_va}

    # ---- 2. final models on every real window (true added share = 0 by construction)
    t1 = time.time()
    regs = [joblib.load(MODEL_DIR / f"model_share_v3_s{i}.joblib") for i in range(3)]
    clf = joblib.load(MODEL_DIR / "model_score_v3.joblib")
    nets = [load_cnn(MODEL_DIR / f"cnn_final_seed{s}.pt") for s in (0, 1)]
    cache = OUT_DIR.parent / "work" / "real_window_preds.npz"
    if args.resume and cache.exists():
        z = np.load(cache)
        g, pres, c, dyn, fl = z["gbm"], z["presence"], z["cnn"], z["dyn_db"], z["floor_excess"]
        print("resume: real-window predictions reloaded", flush=True)
    else:
        F = par_features(X_bg)
        g = np.clip(np.mean([m.predict(F) for m in regs], axis=0), 0, 1)
        pres = clf.predict_proba(F)[:, 1]
        dyn, fl = F["dyn_db"].to_numpy(), F["share_floor_q0.25"].to_numpy()
        del F
        C = to_channels(X_bg)
        c = np.clip(np.mean([predict_cnn(m, C) for m in nets], axis=0), 0, 1)
        del C
        np.savez(cache, gbm=g, presence=pres, cnn=c, dyn_db=dyn, floor_excess=fl)
    blend = g          # the index is the final model (GBM v3); the CNN is kept as a comparison column
    tot = total_db(X_bg)
    df = pd.DataFrame({"site": site_arr, "recorder": rec_arr, "t0": tt, "gbm": g, "cnn": c, "index": blend,
                       "presence": pres, "total_db": tot, "dyn_db": dyn, "floor_excess": fl})
    df["level_rel_db"] = df["total_db"] - df.groupby("recorder")["total_db"].transform("median")
    # inferred vessel-attributed level, relative to the recorder's median total level (uncalibrated dB)
    df["vessel_rel_db"] = 10 * np.log10(np.maximum(df["index"], 1e-4)) + df["level_rel_db"]
    df["day"] = df["t0"].dt.floor("D")
    df["month"] = df["t0"].dt.to_period("M").astype(str)
    df["hour"] = df["t0"].dt.hour
    df["rec_short"] = df["recorder"].str.replace(r"\.\d+\.\d+$", "", regex=True).str.slice(0, 28)
    df["station_rec"] = df["site"].str.split(" ", n=1).str[1].str.replace("_", " ") + " | " + df["rec_short"]
    print(f"real-window inference: {time.time() - t1:.0f}s", flush=True)
    res["real_windows"] = int(len(df))

    q = [0.5, 0.9, 0.99]
    dist = pd.DataFrame({k: np.quantile(df[k], q) for k in ("gbm", "cnn", "index", "floor_excess")}, index=["p50", "p90", "p99"])
    ids, X_te = load_test()
    sub = pd.read_csv(OUT_DIR / "submission_final.csv", dtype={"ID": str}).set_index("ID").loc[ids]
    dist["final_on_test"] = np.quantile(sub["share_added_vessel"], q)
    dist.to_csv(TAB / "index_quantiles_real_vs_test.csv")
    res["index_quantiles"] = dist.round(4).to_dict()

    # ---- 3. pressure maps: station x month, with day-block CIs
    keys = ["site", "station_rec", "month"]
    cells = []
    for kk, gdf in df.groupby(keys):
        r = day_block_ci(gdf["index"].to_numpy(), gdf["day"].to_numpy())
        r.update(dict(zip(keys, kk)))
        r["level_rel_db"] = gdf["level_rel_db"].median()
        r["vessel_rel_db"] = 10 * np.log10(np.mean(10 ** (gdf["vessel_rel_db"] / 10)))
        r["gbm"], r["cnn"], r["floor_excess"] = gdf["gbm"].mean(), gdf["cnn"].mean(), gdf["floor_excess"].mean()
        cells.append(r)
    cells = pd.DataFrame(cells)
    cells_ok = cells[cells["n_win"] >= 30].copy()
    cells.to_csv(TAB / "pressure_cells_station_month.csv", index=False)
    rho = lambda a, b: float(spearmanr(a, b, nan_policy="omit")[0])
    res["cells"] = {"n_cells_kept": int(len(cells_ok)), "min_windows_per_cell": 30,
                    "median_ci_width": float((cells_ok["hi"] - cells_ok["lo"]).median()),
                    "rho_index_vs_level": rho(cells_ok["mean"], cells_ok["level_rel_db"]),
                    "rho_index_vs_floor_baseline": rho(cells_ok["mean"], cells_ok["floor_excess"]),
                    "rho_gbm_vs_cnn": rho(cells_ok["gbm"], cells_ok["cnn"])}
    print("cells:", res["cells"], flush=True)

    for col, title, fname, cmap in (("mean", "Relative vessel-activity index (mean predicted added-energy share)", "map_index_station_month.png", "viridis"),
                                    ("vessel_rel_db", "Inferred vessel-attributed level, dB re recorder median total level (uncalibrated)", "map_vessel_db_station_month.png", "magma"),
                                    ("level_rel_db", "Total received level, dB re recorder median (uncalibrated)", "map_total_db_station_month.png", "cividis")):
        grid = cells_ok.pivot_table(index="station_rec", columns="month", values=col)
        allm = pd.period_range(min(grid.columns), max(grid.columns), freq="M").astype(str)
        grid = grid.reindex(columns=allm)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        im = ax.imshow(np.ma.masked_invalid(grid.to_numpy()), aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_yticks(range(len(grid.index)))
        ax.set_yticklabels(grid.index, fontsize=6)
        step = 6
        ax.set_xticks(range(0, len(allm), step))
        ax.set_xticklabels(allm[::step], rotation=90, fontsize=6)
        ax.set_xlabel("month (export clock)")
        ax.set_title(title + "\nwhite = no data or fewer than 30 windows", fontsize=8)
        cb = plt.colorbar(im, ax=ax, fraction=0.025)
        cb.ax.tick_params(labelsize=6)
        plt.tight_layout()
        plt.savefig(FIG / fname, dpi=200)
        plt.close()

    # ---- 4. site map (no interpolation: values only where recorders were)
    st = pd.read_csv(DATA_DIR / "South_African_Real_Acoustics" / "stations.csv")
    site_stats = []
    for s, gdf in df.groupby("site"):
        r = day_block_ci(gdf["index"].to_numpy(), gdf["day"].to_numpy())
        r["site"] = s
        r["p90"] = float(np.quantile(gdf["index"], 0.9))
        r["frac_gt_0p2"] = float((gdf["index"] > 0.2).mean())
        site_stats.append(r)
    site_stats = pd.DataFrame(site_stats).merge(st[["site", "site_name", "latitude_candidate", "longitude_candidate",
                                                    "latitude_alternative", "longitude_alternative", "coordinate_status"]], on="site")
    site_stats.to_csv(TAB / "site_summary.csv", index=False)
    res["site_summary"] = site_stats[["site_name", "mean", "lo", "hi", "n_win", "n_days", "p90", "frac_gt_0p2"]].round(4).to_dict(orient="records")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    sc = ax[0].scatter(site_stats["longitude_candidate"], site_stats["latitude_candidate"], c=site_stats["mean"],
                       s=30 + 300 * np.sqrt(site_stats["n_win"] / site_stats["n_win"].max()), cmap="viridis",
                       edgecolor="k", vmin=0, vmax=max(0.05, site_stats["mean"].max()))
    alt = site_stats.dropna(subset=["latitude_alternative"])
    ax[0].scatter(alt["longitude_alternative"], alt["latitude_alternative"], marker="x", c="red", s=18, lw=0.8,
                  label="alternative Saldanha coordinate", zorder=3)
    offsets = {"Richards Bay": (-60, 10), "Durban": (-45, 8), "Saldanha Bay": (8, 8), "Sea Point": (-48, 6),
               "Fish Hoek": (6, -12), "St Francis": (-20, -16), "St Croix": (-28, 12), "Bird Island": (8, 6)}
    for _, r in site_stats.iterrows():
        dx, dy = offsets.get(r["site_name"], (5, 5))
        ax[0].annotate(f"{r['site_name']} {r['mean']:.3f}", (r["longitude_candidate"], r["latitude_candidate"]),
                       fontsize=6, xytext=(dx, dy), textcoords="offset points")
    lat0 = -35.2
    km_per_deg = 111.32 * np.cos(np.deg2rad(31.5))
    ax[0].plot([17.5, 17.5 + 200 / km_per_deg], [lat0, lat0], "k-", lw=2)
    ax[0].text(17.5, lat0 + 0.12, "200 km", fontsize=6)
    ax[0].set_xlim(17, 33.5)
    ax[0].set_ylim(-35.5, -28)
    ax[0].set_aspect(1 / np.cos(np.deg2rad(31.5)))
    ax[0].set_xlabel("longitude (deg E)")
    ax[0].set_ylabel("latitude (deg)")
    ax[0].legend(fontsize=6, loc="upper left")
    ax[0].set_title("Station mean relative vessel-activity index (CIs in Table 4)\nmarker area ~ number of windows; no spatial interpolation", fontsize=7)
    cb = plt.colorbar(sc, ax=ax[0], fraction=0.03)
    cb.ax.tick_params(labelsize=6)
    hp = df.groupby(["site", "hour"])["index"].mean().unstack(0)
    for s in hp.columns:
        ax[1].plot(hp.index, hp[s], marker=".", lw=0.8, label=s.split(" ", 1)[1].replace("_", " "))
    ax[1].set_xlabel("hour of day (export clock, timezone unverified)")
    ax[1].set_ylabel("mean index")
    ax[1].set_title("Diurnal profile per station", fontsize=7)
    ax[1].legend(fontsize=5, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG / "map_sites_and_diurnal.png", dpi=200)
    plt.close()

    # ---- 5. correspondence with observed signals: example windows across the index range
    rng = np.random.default_rng(SEED)
    picks = {"top 0.1% index": rng.choice(np.where(df["index"] >= df["index"].quantile(0.999))[0], 3, replace=False),
             "median index": rng.choice(np.where(np.abs(df["index"] - df["index"].median()) < 0.002)[0], 3, replace=False),
             "high floor-excess, low index": rng.choice(np.where((df["floor_excess"] > df["floor_excess"].quantile(0.95)) &
                                                                (df["index"] < df["index"].quantile(0.5)))[0], 3, replace=False)}
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.4), gridspec_kw={"hspace": 0.55})
    ex_rows = []
    for i, (name, ids_) in enumerate(picks.items()):
        for j, w in enumerate(ids_):
            x = X_bg[w].astype(float)
            rel = x - np.nanmedian(x, axis=0, keepdims=True)
            im = axes[i, j].imshow(rel.T, aspect="auto", origin="lower", vmin=-10, vmax=20, cmap="viridis")
            r = df.iloc[w]
            stn = r["site"].split(" ", 1)[1].replace("_", " ")
            axes[i, j].set_title(f"[{name}] {stn} {r['t0']:%Y-%m-%d %H:%M}\nGBM {r['gbm']:.2f}  CNN {r['cnn']:.2f}  floor-excess {r['floor_excess']:.2f}  dyn {r['dyn_db']:.1f} dB",
                                 fontsize=6)
            axes[i, j].set_yticks([0, 8, 16, 24])
            axes[i, j].set_yticklabels([f"{BAND_CENTRES[b]:.0f}" for b in (0, 8, 16, 24)], fontsize=5)
            axes[i, j].tick_params(labelsize=5)
            if j == 0:
                axes[i, j].set_ylabel("band centre (Hz)", fontsize=6)
            if i == 2:
                axes[i, j].set_xlabel("minute in window", fontsize=6)
            ex_rows.append({"group": name, "window": int(w), "site": r["site"], "recorder": r["recorder"], "t0": str(r["t0"]),
                            "gbm": r["gbm"], "cnn": r["cnn"], "index": r["index"], "floor_excess": r["floor_excess"], "dyn_db": r["dyn_db"]})
    cb = fig.colorbar(im, ax=axes, fraction=0.02)
    cb.set_label("dB re band median of the window", fontsize=6)
    plt.savefig(FIG / "examples_real_windows.png", dpi=200, bbox_inches="tight")
    plt.close()
    pd.DataFrame(ex_rows).to_csv(TAB / "example_windows.csv", index=False)

    # what characterises the highest-index real windows (whole sample, not hand-picked)
    lin_min = np.nansum(10 ** (X_bg.astype(np.float64) / 10), axis=2)
    tot_min = 10 * np.log10(lin_min)
    df["dropout_db"] = np.median(tot_min, axis=1) - tot_min.min(axis=1)
    df["edge_7d"] = ((df.groupby("recorder")["t0"].transform("max") - df["t0"]).dt.total_seconds() < 7 * 86400) | \
                    ((df["t0"] - df.groupby("recorder")["t0"].transform("min")).dt.total_seconds() < 7 * 86400)
    top1 = df["index"] >= df["index"].quantile(0.99)
    prof = {}
    for name, m in (("top 1% index", top1), ("other 99%", ~top1)):
        d = df[m]
        prof[name] = {"n": int(m.sum()), "median_dyn_db": float(d["dyn_db"].median()),
                      "median_level_rel_db": float(d["level_rel_db"].median()),
                      "frac_dropout_gt6db": float((d["dropout_db"] > 6).mean()),
                      "frac_within_7d_of_deployment_edge": float(d["edge_7d"].mean()),
                      "median_floor_excess": float(d["floor_excess"].median())}
    res["top_index_profile"] = prof
    print("top-index profile:", prof, flush=True)

    # whole-sample correspondence: index vs observed signal descriptors, per recorder
    corr = df.groupby("recorder").apply(lambda d: pd.Series({
        "n": len(d), "rho_index_level": rho(d["index"], d["total_db"]), "rho_index_dyn": rho(d["index"], d["dyn_db"]),
        "rho_index_floor": rho(d["index"], d["floor_excess"]), "rho_gbm_cnn": rho(d["gbm"], d["cnn"]),
        "mean_index": d["index"].mean()}))
    corr.to_csv(TAB / "correspondence_by_recorder.csv")
    res["correspondence_all_windows"] = {"rho_index_level": rho(df["index"], df["level_rel_db"]),
                                         "rho_index_dyn": rho(df["index"], df["dyn_db"]),
                                         "rho_index_floor": rho(df["index"], df["floor_excess"]),
                                         "rho_gbm_cnn": rho(df["gbm"], df["cnn"])}

    # ---- 6. failure / control tests
    #  a) counterfactual dropouts on held-out-site backgrounds (true share = 0)
    rng = np.random.default_rng(3)
    va = np.where(np.isin(site_arr, ["7 St_Francis", "13 Saldhana Bay"]))[0]
    Xc = X_bg[rng.choice(va, 1500, replace=False)].astype(np.float32)
    cf = []
    for n_min in (1, 3):
        for depth in (0, 10, 20):
            Y = Xc.copy()
            r2 = np.random.default_rng(10 + n_min)
            for i in range(len(Y)):
                m = r2.choice(np.arange(1, 14), n_min, replace=False)
                Y[i][m, :] -= depth
            Y = np.round(Y * 10) / 10
            Fy = par_features(Y)
            gy = np.clip(np.mean([m.predict(Fy) for m in regs], axis=0), 0, 1)
            cy = np.clip(np.mean([predict_cnn(m, to_channels(Y)) for m in nets], axis=0), 0, 1)
            cf.append({"minutes_lowered": n_min, "depth_db": depth, "gbm": gy.mean(), "cnn": cy.mean(), "final": gy.mean(), "average": (0.5 * gy + 0.5 * cy).mean()})
    cf = pd.DataFrame(cf)
    cf.to_csv(TAB / "counterfactual_dropouts.csv", index=False)
    res["counterfactual_dropouts"] = cf.round(4).to_dict(orient="records")

    #  b) dose-response on real held-out backgrounds: known added share, fixed bump passage
    rows = []
    rng = np.random.default_rng(5)
    Xb = X_bg[rng.choice(va, 1000, replace=False)]
    for share in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6):
        Xs = []
        for x in Xb:
            lin = 10 ** (x.astype(np.float64) / 10)
            if share > 0:
                p = sample_bump(rng)
                lin = lin + share / (1 - share) * lin.sum() / p.sum() * p
            Xs.append(np.round(10 * np.log10(lin) * 10) / 10)
        Xs = np.stack(Xs).astype(np.float32)
        Fs = par_features(Xs)
        gs = np.clip(np.mean([m.predict(Fs) for m in regs], axis=0), 0, 1)
        cs = np.clip(np.mean([predict_cnn(m, to_channels(Xs)) for m in nets], axis=0), 0, 1)
        fs = Fs["share_floor_q0.25"].to_numpy()
        for name, p in (("GBM", gs), ("CNN", cs), ("GBM+CNN average", 0.5 * gs + 0.5 * cs), ("baseline: floor excess", fs)):
            rows.append({"true_share": share, "model": name, "mean_pred": p.mean(), "p10": np.quantile(p, 0.1), "p90": np.quantile(p, 0.9)})
    dose = pd.DataFrame(rows)
    dose.to_csv(TAB / "dose_response_heldout.csv", index=False)
    res["dose_response"] = dose.round(4).to_dict(orient="records")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for name, d in dose.groupby("model"):
        ax[0].errorbar(d["true_share"], d["mean_pred"], yerr=[d["mean_pred"] - d["p10"], d["p90"] - d["mean_pred"]],
                       marker="o", ms=3, capsize=2, lw=1, label=name)
    ax[0].plot([0, 0.6], [0, 0.6], "k--", lw=0.6)
    ax[0].set_xlabel("true added share (bump passage, held-out stations)")
    ax[0].set_ylabel("predicted share (mean, 10-90%)")
    ax[0].legend(fontsize=6)
    ax[0].set_title("Dose-response on real held-out backgrounds", fontsize=8)
    for name in ("gbm", "cnn", "average"):
        for n_min, d in cf.groupby("minutes_lowered"):
            ax[1].plot(d["depth_db"], d[name], marker="o", ms=3, lw=1, label=f"{name}, {n_min} min lowered")
    ax[1].set_xlabel("artificial level drop (dB, all bands)")
    ax[1].set_ylabel("mean predicted share (true = 0)")
    ax[1].set_title("Counterfactual: recorder dropouts", fontsize=8)
    ax[1].legend(fontsize=5)
    plt.tight_layout()
    plt.savefig(FIG / "controls_dose_dropout.png", dpi=200)
    plt.close()

    #  c) end-of-deployment artefact (Richards Bay 201383949): very low levels inflate the index
    d_end = (df.groupby("recorder")["t0"].transform("max") - df["t0"]).dt.total_seconds() / 86400
    low10 = df["total_db"] < df["total_db"].quantile(0.10)
    res["low_level_windows"] = {"global_p10_total_db": float(df["total_db"].quantile(0.10)),
                                "mean_index_low10": float(df.loc[low10, "index"].mean()),
                                "mean_index_rest": float(df.loc[~low10, "index"].mean()),
                                "mean_index_last7d_all_recorders": float(df.loc[d_end < 7, "index"].mean())}

    #  d) test-vs-training-background input shift (descriptive only)
    def rect_frac(X, thr=15.0):
        out = 0
        for x in X:
            rel = x - np.nanmedian(x, axis=0, keepdims=True)
            lab, k = cc_label(np.nan_to_num(rel, nan=-99.0) > thr)
            if k == 0:
                continue
            sizes = np.bincount(lab.ravel())[1:]
            j = int(sizes.argmax()) + 1
            r_, c_ = np.where(lab == j)
            if sizes[j - 1] >= 12 and sizes[j - 1] / ((np.ptp(r_) + 1) * (np.ptp(c_) + 1)) >= 0.9:
                out += 1
        return out / len(X)
    sub_bg = X_bg[np.random.default_rng(0).choice(len(X_bg), 5000, replace=False)]
    Ft_te = par_features(X_te)
    Fb = par_features(sub_bg)
    shift = {"dyn_db_median": [float(Fb["dyn_db"].median()), float(Ft_te["dyn_db"].median())],
             "floor_excess_median": [float(Fb["share_floor_q0.25"].median()), float(Ft_te["share_floor_q0.25"].median())],
             "rectangular_block_fraction": [rect_frac(sub_bg), rect_frac(X_te)]}
    res["input_shift_bg_vs_test"] = shift

    # ---- 7. interpretability: grouped permutation importance of the GBM on held-out sites
    rng = np.random.default_rng(7)
    rng_split = np.random.default_rng(SEED)
    is_val = np.isin(site_arr, ["7 St_Francis", "13 Saldhana Bay"])
    _ = cap_per_recorder(np.where(~is_val)[0], 3000, rng_split, rec_arr)
    val_idx = cap_per_recorder(np.where(is_val)[0], 3000, rng_split, rec_arr)
    Xv, yv = build_set(X_bg, val_idx, 4000, seed=2)
    Fv = par_features(Xv)
    base_p = np.clip(np.mean([m.predict(Fv) for m in regs], axis=0), 0, 1)
    base = rmse(yv, base_p)
    res["heldout_site_val"] = {"n": len(yv), "score_gbm": 1 - base}
    cv_c = np.clip(np.mean([predict_cnn(m, to_channels(Xv)) for m in nets], axis=0), 0, 1)
    res["heldout_site_val"].update({"score_cnn_note": "CNN v4 saw these stations in training", "score_cnn": 1 - rmse(yv, cv_c)})
    fam = pd.Series({c_: feature_family(c_) for c_ in Fv.columns})
    imp = []
    for f, cols in fam.groupby(fam).groups.items():
        cols = list(cols)
        d = []
        for _ in range(3):
            Xp = Fv.copy()
            Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]
            d.append(rmse(yv, np.clip(np.mean([m.predict(Xp) for m in regs], axis=0), 0, 1)) - base)
        imp.append({"family": f, "n_features": len(cols), "rmse_increase": float(np.mean(d)), "sd": float(np.std(d))})
    imp = pd.DataFrame(imp).sort_values("rmse_increase", ascending=False)
    imp.to_csv(TAB / "permutation_importance.csv", index=False)
    res["permutation_importance"] = imp.round(4).to_dict(orient="records")

    # CV figure
    order = summ.index.tolist()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(range(len(order)), summ["score_mean"], xerr=summ["score_std"].fillna(0), color="tab:blue", alpha=0.75)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 0.95)
    ax.set_xlabel("1 - RMSE on simulated mixtures, held-out recorders (mean +- sd over folds)")
    plt.tight_layout()
    plt.savefig(FIG / "cv_models_baselines.png", dpi=200)
    plt.close()

    res["runtime_seconds"] = round(time.time() - T0)
    (OUT_DIR / "analysis.json").write_text(json.dumps(res, indent=2, default=str))
    print("done in", res["runtime_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
