"""Build the research write-up PDF from outputs/ (run after 03_predict.py and 04_realdata_analysis.py).

Usage:  python 05_build_report.py [--author "Name (Zindi: username)"]
Writes: outputs/writeup.pdf
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import OUT_DIR
from report_lib import (CAP, H1, H2, SMALL, SUB, TEXT_W, TITLE, PageBreak, Spacer, build, cm, fig, p, table)

FIG, TAB = OUT_DIR / "figures", OUT_DIR / "tables"

# Public leaderboard scores of our own submissions (reported by Zindi, ~30% of the test windows).
LB = [("v4 CNN, bump passages + 12 dB channel augmentation", "submission_v4_cnn.csv", 0.759172355),
      ("v0 GBM, 70 features, bump passages", "submission_v0_synthetic_passages.csv", 0.760751011),
      ("v8 GBM v3 + recorder-dropout augmentation", "submission_v8_gbm_dropout_aug.csv", 0.771568479),
      ("v3 GBM, 100 features, bump passages (final)", "submission_v3_grid_fixed.csv", 0.777627345),
      ("v10 a-priori average 0.5 v3 + 0.5 v4", "submission_v10_blend_gbm_cnn.csv", 0.77499958),
      ("v7 CNN, mixture of passage simulators", "submission_v7_cnn_mix.csv", 0.707927644),
      ("v6 max(CNN plain, CNN domain-randomised)", "submission_v6_cnn_max.csv", 0.688523309),
      ("v9 GBM trained on VTUAD real passages", "submission_v9_gbm_vtuad_base.csv", 0.678315436)]


def f3(x):
    return f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="[Author name] (Zindi: [username])")
    args = ap.parse_args()
    A = json.loads((OUT_DIR / "analysis.json").read_text())
    inf = json.loads((OUT_DIR / "inference_report.json").read_text())
    cv = pd.read_csv(TAB / "cv_summary.csv")
    cvf = pd.read_csv(TAB / "cv_by_fold.csv")
    bins = pd.read_csv(TAB / "cv_by_share_bin.csv")
    imp = pd.read_csv(TAB / "permutation_importance.csv")
    dose = pd.read_csv(TAB / "dose_response_heldout.csv")
    cf = pd.read_csv(TAB / "counterfactual_dropouts.csv")
    sites = pd.read_csv(TAB / "site_summary.csv")
    cells = pd.read_csv(TAB / "pressure_cells_station_month.csv")
    corr = pd.read_csv(TAB / "correspondence_by_recorder.csv")
    ex = pd.read_csv(TAB / "example_windows.csv")

    g = lambda name: cv.set_index("model").loc[name]
    gbm, floor_b, energy_b = g("GBM, all 100 features"), g("baseline: excess over band floor (no learning)"), g("baseline: received energy (GBM on total dB)")
    zero_b, mean_b = g("constant: zero"), g("constant: train mean")
    f0 = cvf[cvf["fold"] == 0].set_index("model")
    has_cnn = "CNN (fold 0 only)" in f0.index
    C = A["cells"]
    shift = A["input_shift_bg_vs_test"]
    q = A["index_quantiles"]
    hv = A["heldout_site_val"]
    low = A["low_level_windows"]

    s = []
    s.append(p("Conservative estimation of added vessel-noise energy from minute-band summaries, "
               "with hold-out evidence and relative pressure maps for the South African coast", TITLE))
    s.append(p(f"{args.author} &nbsp;|&nbsp; Zindi Underwater Vessel Noise Challenge &nbsp;|&nbsp; December 2026", SUB))

    # ------------------------------------------------------------------ 1
    s.append(p("1. Summary", H1))
    s.append(p(
        "We estimate, for each 15-minute window of 25 third-octave bands (31.6 Hz to 7.9 kHz), the fraction of the window's "
        "linear energy contributed by a controlled vessel-passage addition. No verified vessel labels exist, so every model is trained on "
        f"<b>simulated mixtures built on {A['real_windows']:,} real South African background windows</b>, cleaned only for technical artefacts. "
        "The final predictor is a gradient-boosting model on 100 relative time-frequency features (GBM). A small convolutional network (CNN) and an a-priori "
        "equal-weight GBM+CNN average are reported as comparisons. The final model uses no external audio, no AIS data and no absolute level. Key findings:"))
    bullets = [
        f"On simulated mixtures over <b>held-out recorders</b> (5 folds), the GBM scores 1-RMSE = {f3(gbm.score_mean)} &plusmn; {f3(gbm.score_std)}. "
        f"Simple baselines score lower: received energy {f3(energy_b.score_mean)}, excess energy above each band's floor {f3(floor_b.score_mean)}, constant zero {f3(zero_b.score_mean)}.",
        "The public leaderboard is much lower (best 0.778, the final GBM). Across our eight scored submissions, <b>the score decreases as the mean predicted share increases</b>, and a CNN that predicts almost zero still scores 0.759. "
        f"Transient structures are strongly visible in the test inputs: a rectangular block of more than 15 dB occurs in {shift['rectangular_block_fraction'][1]:.0%} of test windows against "
        f"{shift['rectangular_block_fraction'][0]:.1%} of released backgrounds. Most of their energy is therefore not the scored addition, which is consistent with natural vessel noise in the withheld backgrounds.",
        f"On real backgrounds, where the added share is zero by construction, the final index has median {q['index']['p50']:.3f} and 99th percentile {q['index']['p99']:.3f}, "
        "and it grows monotonically with known added shares. However, its highest real-data values come from slow drifts, dropouts and deployment edges, not from identifiable passages. "
        "This is a documented failure mode, and the reason we do not call the index a vessel detector.",
        f"Pressure maps of a <b>relative</b> index (station x month, {C['n_cells_kept']} cells with at least 30 windows, 95% day-block bootstrap intervals) are independent of "
        f"received level (Spearman {C['rho_index_vs_level']:+.2f} across cells). Physical pressure is not claimed: no recorder calibration is available.",
    ]
    for b in bullets:
        s.append(p("&bull; " + b))

    # ------------------------------------------------------------------ 2
    s.append(p("2. Data, cleaning and simulator", H1))
    s.append(p(
        "<b>Real data.</b> The 10 released station files (1,715,779 minute rows) are restricted to MinRes rows with the duration and finite-band quality flags. "
        "We drop flat sentinel rows (-156.5 dB) and, for recorders whose first minute after a gap is more than 3 dB louder than the next five (a start-up artefact), the first minute of each run. "
        f"Runs of consecutive minutes are cut into non-overlapping 15-minute windows: {A['real_windows']:,} windows from 8 stations and 11 recorders (Table A1). "
        "Cape Recife and Riy Banks yield no complete 15-minute run. Natural transients, including possible vessels, are <i>not</i> removed: unlabelled windows are not negatives. "
        "The export clock is kept as is (timezone unverified)."))
    s.append(p(
        "<b>Simulator.</b> A training example adds a unit-free passage <i>P</i> (15 x 25, linear energy) to a real background <i>B</i>: "
        "<i>M = B + s/(1-s) &middot; &Sigma;B/&Sigma;P &middot; P</i>. Here 25% of examples have <i>s</i> = 0, and the rest draw <i>s</i> half uniform on [0.01, 0.9] and half log-uniform on [0.002, 0.9]. "
        "The passage is a smooth temporal bump (centre 2-12 min, width 1.5-5 min) with a random spectral tilt of -25 to +5 dB per decade and 2 dB band jitter. "
        "For the CNN, a random smooth channel response of up to 12 dB is also applied. Minute 1 (30%) and minute 15 (10%) are hidden as NaN, and mixtures are rounded to the 0.1 dB grid of the inputs. "
        "The label is recomputed exactly as the challenge target (added over mixture energy on observed cells). These constants were fixed a priori. Passages from the VTUAD corpus and a mixture of "
        "simulators were also tried (v7, v9). They scored better on matching simulated validation but worse on the leaderboard (Table 2), so the final models keep the generic bump."))
    s.append(p(
        "<b>Models.</b> GBM: 100 NaN-aware relative features, namely per-band energy shares (spec), excess above per-band minute quantiles (share_floor, excess_spec), "
        "sorted minute-energy profile (minute_rank), per-band peak minus median (band_dyn), centroid and spectral-change statistics (time_freq_change), "
        "dynamic range and observed-minute count. We average three HistGradientBoosting regressors (300 iterations, learning rate 0.08, seeds 0-2), trained on 40,000 mixtures over "
        "backgrounds from 6 stations with St Francis and Saldanha Bay held out. A HistGradientBoosting classifier of presence gives <i>score_added_vessel</i>. "
        "CNN: three input channels (dB relative to band median, dB share of window energy, observed mask), three conv blocks with 88k parameters and a sigmoid output, "
        "trained on 25,000 mixtures over all recorders with MSE, AdamW and one-cycle learning rate for 20 epochs, two seeds. An equal-weight GBM+CNN average (weight fixed a priori) scored 0.7750 on the leaderboard against 0.7776 for the GBM alone, so the submitted share is the GBM's; "
        "the CNN and the average are kept as ablations."))

    # ------------------------------------------------------------------ 3
    s.append(p("3. Hold-out evaluation on simulated mixtures", H1))
    s.append(p(
        f"Folds hold out whole recorders (balanced round-robin by size). Each fold trains on {A['cv_sizes']['train_mixtures_per_fold']:,} mixtures over the other recorders "
        f"(at most 2,500 windows per recorder) and is scored on {A['cv_sizes']['val_mixtures_per_fold']:,} mixtures over the held-out recorders. Nothing was tuned on these folds after the fact. "
        "The CNN is retrained on fold 0 only (compute). Table 1 compares learned models with simple acoustic baselines and feature-family ablations."))
    rows = [["setting", "1-RMSE (mean &plusmn; sd)", "macro RMSE", "folds"]]
    for _, r in cv.iterrows():
        sd = "" if np.isnan(r.score_std) else f" &plusmn; {r.score_std:.3f}"
        rows.append([r.model, f"{r.score_mean:.3f}{sd}", f"{r.macro_rmse_mean:.3f}", int(r.folds)])
    s.append(table(rows, [8.2 * cm, 3.2 * cm, 2.2 * cm, 1.3 * cm],
                   "<b>Table 1.</b> Simulated mixtures on held-out recorders. Macro RMSE averages RMSE over share bins "
                   "(0, 0-1%, 1-5%, 5-15%, 15-40%, 40-100%) so that no share range dominates. Baselines: received energy only; excess energy above "
                   "each band's 25th-percentile minute (no learning); constants."))
    gb = bins[bins["model"] == "GBM, all 100 features"].groupby("bin", sort=False)[["rmse", "bias"]].mean()
    s.append(p(
        f"The GBM's errors concentrate at both ends. It over-predicts windows without an addition (bias {gb['bias'].iloc[0]:+.3f} at share 0) and under-predicts large "
        f"additions (bias {gb['bias'].iloc[-1]:+.3f} above 40%), the usual shrinkage of a regressor facing ambiguous backgrounds. "
        f"On the two held-out stations (St Francis, Saldanha Bay; {hv['n']:,} mixtures) the submitted GBM scores {hv['score_gbm']:.3f}. "
        + (f"On fold 0 the CNN scores {f0.loc['CNN (fold 0 only)', 'score']:.3f} and the average {f0.loc['GBM + CNN average (fold 0 only)', 'score']:.3f}, "
           f"against {f0.loc['GBM, all 100 features', 'score']:.3f} for the GBM alone." if has_cnn else "")))

    s.append(p("<b>The leaderboard shows a transfer gap.</b> Table 2 lists every scored submission with its mean predicted share on the test windows. "
               "The leaderboard was used only to choose between already-trained models, never to fit weights or per-window values.", ))
    rows = [["submission", "mean share", "sd", "public 1-RMSE"]]
    for name, f, sc in LB:
        try:
            v = pd.read_csv(OUT_DIR.parent.parent / f)["share_added_vessel"]
            rows.append([name, f"{v.mean():.3f}", f"{v.std():.3f}", f"{sc:.4f}"])
        except FileNotFoundError:
            rows.append([name, "", "", f"{sc:.4f}"])
    s.append(table(rows, [8.6 * cm, 2.2 * cm, 1.6 * cm, 2.6 * cm],
                   "<b>Table 2.</b> Public leaderboard (about 30% of 1,500 test windows) of our scored submissions. A near-zero predictor (v4) reaches 0.759, "
                   "so the target's root-mean-square is about 0.24. Submissions with a higher mean prediction score lower; the final submission is v3."))
    s.append(p(
        f"The test inputs differ from the released backgrounds. Their median within-window dynamic range is {shift['dyn_db_median'][1]:.1f} dB against {shift['dyn_db_median'][0]:.1f} dB, "
        f"and the median excess above the band floor is {shift['floor_excess_median'][1]:.2f} against {shift['floor_excess_median'][0]:.2f}. "
        "Yet the scored target is small on average. We conclude that much of the transient energy in the test windows belongs to their backgrounds, which come from withheld stations and periods, for example harbour sites. "
        "It is not the scored addition. A model that attributes every transient to the addition is wrong exactly where natural vessels are frequent. "
        "<b>Synthetic hold-out scores therefore do not establish accuracy on natural vessel activity</b>, and the conservative models transfer best."))

    # ------------------------------------------------------------------ 4
    s.append(p("4. Behaviour on real South African measurements", H1))
    s.append(p(
        f"<b>Zero-addition behaviour.</b> On all {A['real_windows']:,} real windows (true added share 0, natural vessels possible) the final index has median {q['index']['p50']:.3f}, "
        f"90th percentile {q['index']['p90']:.3f} and 99th percentile {q['index']['p99']:.3f}. The raw floor-excess baseline gives {q['floor_excess']['p50']:.3f} / {q['floor_excess']['p90']:.3f} / {q['floor_excess']['p99']:.3f}: "
        "the baseline treats ordinary background fluctuation as signal, while the learned index stays low for the vast majority of real windows."))
    d = dose.pivot_table(index="true_share", columns="model", values="mean_pred")
    s.append(p(
        "<b>Dose-response on held-out real backgrounds.</b> Known additions (bump passages, 1,000 St Francis and Saldanha windows per level) are recovered monotonically "
        f"(Figure 1, left). At true share 0 / 0.1 / 0.4 the final index averages {d['GBM'].loc[0.0]:.3f} / {d['GBM'].loc[0.1]:.3f} / {d['GBM'].loc[0.4]:.3f}. "
        f"The GBM over-predicts at zero and under-estimates large shares (regression shrinkage). The CNN tracks the identity more closely on these bump additions ({d['CNN'].loc[0.0]:.3f} / {d['CNN'].loc[0.4]:.3f}), "
        "but it transferred worse to the leaderboard, alone (0.759) and in the average (0.775)."))
    c3 = cf[(cf["minutes_lowered"] == 3)].set_index("depth_db")["final"]
    s.append(p(
        f"<b>Interference control: recorder dropouts.</b> Lowering 3 random minutes by 20 dB in all bands of real backgrounds raises the mean final index from {c3.loc[0]:.3f} to {c3.loc[20]:.3f} (Figure 1, right). "
        "A dropout makes the other minutes look like an event. The effect comes entirely from the GBM, whose excess-over-floor features read a dropout as a floor. "
        "The CNN is insensitive to dropouts (its mean even decreases), which motivated the GBM+CNN average; that average scored lower on the leaderboard, so the final model keeps the GBM and we flag dropout windows instead. Real dropout depths are mostly below 6 dB (90th percentile 6.2 dB in our EDA), but deployment ends are affected: "
        f"windows in the lowest 10% of received level average {low['mean_index_low10']:.3f} against {low['mean_index_rest']:.3f} for the rest."))
    s.append(fig(FIG / "controls_dose_dropout.png",
                 "<b>Figure 1.</b> Left: predicted vs known added share on real held-out backgrounds (mean, 10-90% band); dashed: identity. "
                 "Right: counterfactual where 1 or 3 minutes are lowered by 0-20 dB in real windows without an addition."))
    cw = A["correspondence_all_windows"]
    tp = A["top_index_profile"]
    t1, t9 = tp["top 1% index"], tp["other 99%"]
    s.append(p(
        f"<b>Correspondence with observed signals: a negative result.</b> Over all real windows the index is essentially uncorrelated with within-window dynamic range "
        f"(Spearman {cw['rho_index_dyn']:+.2f}), with the floor-excess baseline ({cw['rho_index_floor']:+.2f}) and with relative received level ({cw['rho_index_level']:+.2f}). "
        f"GBM and CNN agree only moderately (Spearman {cw['rho_gbm_cnn']:+.2f} over windows, {C['rho_gbm_vs_cnn']:+.2f} over cells), and we use their disagreement as an uncertainty flag. "
        f"Figure 2 shows windows drawn from three groups. The <b>highest-index real windows are not clear passages</b>: the two Saldanha windows contain broadband or low-frequency level drops of 5-15 dB "
        "lasting one to three minutes (dropout-like), and the Richards Bay window a step drop in level at minute 11. None shows a rise-and-fall passage. "
        f"Over the whole sample, the top 1% by index ({t1['n']:,} windows) has a somewhat larger dynamic range than the rest (median {t1['median_dyn_db']:.1f} against {t9['median_dyn_db']:.1f} dB) and a higher relative level "
        f"({t1['median_level_rel_db']:+.1f} against {abs(t9['median_level_rel_db']):.1f} dB), but "
        f"{t1['frac_dropout_gt6db']:.0%} of these windows contain a minute more than 6 dB below the window median (against {t9['frac_dropout_gt6db']:.0%}), and {t1['frac_within_7d_of_deployment_edge']:.0%} fall within "
        f"7 days of a deployment start or end (against {t9['frac_within_7d_of_deployment_edge']:.0%}). "
        "Windows with strong impulsive or single-minute low-frequency events (high floor excess) receive a low index, as intended, because a passage reference spreads energy over several minutes and many bands. "
        "On real data the index therefore behaves as a <i>detector of slow broadband excess over the window floor</i>, which drifts and dropouts can mimic. It is not a validated vessel detector. "
        "Without AIS aligned to UTC, none of these windows is a confirmed vessel."))
    s.append(fig(FIG / "examples_real_windows.png",
                 "<b>Figure 2.</b> Real windows (dB relative to each band's median over the window), three random draws per group. Titles give station, export time, "
                 "GBM and CNN shares and the floor-excess baseline.", width=TEXT_W))

    # ------------------------------------------------------------------ 5
    s.append(p("5. Pressure maps", H1))
    s.append(p(
        "<b>Definitions.</b> (i) <i>Relative vessel-activity index</i>: the mean predicted added-energy share of the windows in a cell, a dimensionless number in [0, 1]. "
        "(ii) <i>Inferred vessel-attributed level</i>: 10 log10(index x window energy), in dB relative to the recorder's median total level. "
        "(iii) <i>Total received level</i>: dB relative to the recorder's median. All three are relative: the source dB convention is uncalibrated and differs between recorders, "
        "so no physical pressure is claimed. Cells are station x recorder x month of the export clock, kept if they hold at least 30 windows. "
        f"95% intervals come from a bootstrap over whole days, because windows of the same day are dependent ({C['n_cells_kept']} cells, median interval width {C['median_ci_width']:.3f}). "
        "No spatial interpolation is made: stations are 100-1,000 km apart and the sound fields do not connect. Coverage is very uneven (Table A1); white cells are unobserved, not quiet."))
    s.append(fig(FIG / "map_index_station_month.png",
                 "<b>Figure 3.</b> Relative vessel-activity index by station, recorder and month. Values are means of the final model over windows; white means no data or fewer than 30 windows."))
    s.append(fig(FIG / "map_vessel_db_station_month.png",
                 "<b>Figure 4.</b> Inferred vessel-attributed level (dB re recorder median total level). It separates the vessel-attributed part from Figure 5 (total sound)."))
    s.append(fig(FIG / "map_total_db_station_month.png",
                 "<b>Figure 5.</b> Total received level, dB re recorder median: the simple received-energy view."))
    top = sites[sites["n_days"] >= 5].sort_values("mean", ascending=False)      # Sea Point / Fish Hoek: < 5 days
    s.append(p(
        f"Across cells, the index is independent of total level (Spearman {C['rho_index_vs_level']:+.2f}) and of the floor-excess baseline "
        f"({C['rho_index_vs_floor_baseline']:+.2f}). The maps therefore differ from a received-energy map. Given Section 4, however, we read them as maps of "
        "<i>slow broadband excess</i>, an upper-bound proxy for vessel-like energy, rather than of confirmed traffic. Station means (Figure 6, Table 4) are highest at "
        f"{top.iloc[0]['site_name']} ({top.iloc[0]['mean']:.3f} [{top.iloc[0]['lo']:.3f}, {top.iloc[0]['hi']:.3f}]) and {top.iloc[1]['site_name']} "
        f"({top.iloc[1]['mean']:.3f}) and lowest at {top.iloc[-1]['site_name']} ({top.iloc[-1]['mean']:.3f}), among stations with at least 5 days of data. Differences between stations mix vessel traffic, "
        "recorder type, depth, sample rate and deployment period, and cannot be separated with these data. Within-recorder changes over time are the more interpretable signal. "
        "Some high cells are artefacts rather than traffic: the last week of Richards Bay 201383949 (October 2019) has unusually low levels that inflate the index (Section 4)."))
    s.append(fig(FIG / "map_sites_and_diurnal.png",
                 "<b>Figure 6.</b> Left: station means (95% day-block intervals in Table 4) at the working coordinates of stations.csv (x: alternative Saldanha coordinate); "
                 "marker area grows with the number of windows; 200 km scale bar. Right: mean index by hour of the export clock (timezone not verified)."))
    rows = [["station", "windows", "days", "mean index [95% CI]", "p90", "share of windows > 0.2"]]
    for _, r in sites.sort_values("mean", ascending=False).iterrows():
        rows.append([r.site_name, f"{int(r.n_win):,}", int(r.n_days), f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", f"{r.p90:.3f}", f"{r.frac_gt_0p2:.3f}"])
    s.append(table(rows, [3.0 * cm, 1.7 * cm, 1.2 * cm, 4.0 * cm, 1.4 * cm, 3.2 * cm],
                   "<b>Table 4.</b> Station summary of the relative index over all released windows (95% bootstrap over days). "
                   "Sea Point and Fish Hoek each cover fewer than 5 days."))

    # ------------------------------------------------------------------ 6
    s.append(p("6. Interpretability", H1))
    rows = [["feature family", "n", "RMSE increase when permuted"]]
    for _, r in imp.iterrows():
        rows.append([r.family, int(r.n_features), f"{r.rmse_increase:.4f} &plusmn; {r.sd:.4f}"])
    s.append(table(rows, [6 * cm, 1.2 * cm, 5 * cm],
                   "<b>Table 3.</b> Grouped permutation importance of the GBM on held-out-station mixtures (3 permutations)."))
    s.append(p(
        "The predictions rest on <i>where the energy sits relative to each band's own floor over time</i>: excess-above-floor shares, the spectral shape of that excess, "
        "the per-band peak-to-median rise and the minute-energy profile. Absolute level is not an input, and the plain band-share spectrum matters little "
        "(removing it changes the CV score by less than 0.003). A window scores high when several bands rise together above their floors for several minutes and the rise "
        "carries a large part of the window energy. Single-minute or single-band events score low."))

    # ------------------------------------------------------------------ 7
    s.append(p("7. Limitations, failures and what would establish vessel identity", H1))
    for b in [
        "<b>Transfer.</b> The 0.86-0.88 simulated hold-out scores fall to 0.78 on the leaderboard. Our simulator lacks the test's background transients, and the share prior (mean 0.23) is likely higher than the test's. "
        "We report this as a limitation rather than tuning to it, because the rules forbid fitting test inputs.",
        "<b>Natural vessels versus the addition.</b> The model estimates the energy of a coherent transient in excess of the background; it cannot know whether a transient was added or natural. "
        "The real-data index is therefore an upper-bound proxy for vessel-like transient energy, not a vessel detector.",
        "<b>Artefacts.</b> Dropouts, deployment-end low levels and start-up minutes inflate the index (Figure 1). Dropout augmentation (v8) and averaging with the dropout-insensitive CNN (v10) reduce this sensitivity on real backgrounds but both scored slightly lower on the leaderboard (0.772 and 0.775 against 0.778).",
        "<b>No vessel counts or sizes</b> are claimed: no validated source exists for them in the released data.",
        "<b>Additional evidence needed:</b> AIS positions aligned to UTC (the export clock is unverified) within a few kilometres of each hydrophone, harbour movement logs for Saldanha and Richards Bay, "
        "and the original audio (tonal propeller lines, cavitation modulation) would allow confirmed-vessel validation sets. Recorder calibration (hydrophone sensitivity, gain) is needed for absolute pressure.",
    ]:
        s.append(p("&bull; " + b))

    # ------------------------------------------------------------------ 8
    s.append(p("8. Reproducibility", H1))
    s.append(p(
        "The accompanying code archive holds six scripts: build windows, train, predict, analysis, report, plus a shared module. It also contains the submitted weights (5.5 MB) and pinned versions "
        "(Python 3.13.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.17.1, torch 2.12.0 CPU, matplotlib 3.11.2, pyarrow 26.0.1, reportlab 4.4.4). "
        f"Hardware: 8-core laptop CPU, Windows 11, no GPU. Inference takes {inf['inference_seconds']:.0f} s for 1,500 windows, with a peak memory of {inf['peak_memory_mb'] / 1000:.1f} GB. "
        "GBM training takes 24 min and 0.8 GB; CNN training takes about 36 min for 2 seeds. Rebuilding the windows from the parquet files gives an array identical to ours. "
        "Retraining the GBM, which is the final model, reproduces the submitted predictions exactly (maximum difference 0.0). The CNN (ablation only) is seeded but its original background subset came from a "
        "notebook-global generator, so retraining gives an equivalent but not identical model; the submitted weights reproduce the file within 5e-9. "
        "The analysis script regenerates every figure and table here in about 80 min on 8 cores (5 min with --resume, which reuses the saved CV and real-window predictions). No external dataset is used by the final models. "
        "VTUAD (Zenodo) and three HearMyShip clips were used only in rejected exploratory versions."))

    # ------------------------------------------------------------------ appendix
    s.append(PageBreak())
    s.append(p("Appendix A. Coverage of the released windows", H1))
    cov = cells.groupby(["site", "station_rec"]).agg(windows=("n_win", "sum"), days=("n_days", "sum"),
                                                     months=("month", "nunique"), first=("month", "min"), last=("month", "max")).reset_index()
    rows = [["station | recorder", "windows", "days", "months", "first", "last"]]
    for _, r in cov.iterrows():
        rows.append([r.station_rec, f"{int(r.windows):,}", int(r.days), int(r.months), r["first"], r["last"]])
    s.append(table(rows, [7.2 * cm, 1.6 * cm, 1.2 * cm, 1.3 * cm, 1.5 * cm, 1.5 * cm],
                   "<b>Table A1.</b> 15-minute windows per station and recorder (export clock)."))
    rows = [["recorder", "n", "mean index", "rho(index, level)", "rho(index, dyn)", "rho(GBM, CNN)"]]
    for _, r in corr.iterrows():
        rows.append([r.recorder[:34], int(r.n), f"{r.mean_index:.3f}", f"{r.rho_index_level:+.2f}", f"{r.rho_index_dyn:+.2f}", f"{r.rho_gbm_cnn:+.2f}"])
    s.append(table(rows, [6.0 * cm, 1.3 * cm, 1.7 * cm, 2.2 * cm, 2.0 * cm, 2.0 * cm],
                   "<b>Table A2.</b> Whole-sample correspondence per recorder (Spearman over all windows)."))
    s.append(p("Appendix B. Data sources", H1))
    s.append(p("South African real acoustic measurements (SAEON, SANBI, SA URN Consortium), challenge release, used under the challenge terms and not redistributed. "
               "Exploratory only, not used by the final models: VTUAD vessel clips (Zenodo, strict-interval WAV vessel subset; licence as stated by its providers) and HearMyShip "
               "sample clips (three 20 s CPA recordings). Source links and versions are shared on the challenge discussion board as the rules require.", SMALL))

    out = OUT_DIR / "writeup.pdf"
    build(out, s)
    print("wrote", out)


if __name__ == "__main__":
    main()
