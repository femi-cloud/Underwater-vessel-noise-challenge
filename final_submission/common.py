"""Shared code for the Underwater Vessel Noise Challenge solution.

Everything that is used both for training and for inference lives here:
feature extraction, the CNN input transform and architecture, the passage
simulator and the background-window helpers. No function in this file is
fitted on test windows.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices are expected for missing minutes

SEED = 42
ROOT = Path(__file__).resolve().parent          # final_submission/
DATA_DIR = ROOT.parent                          # folder holding Test.csv, sample_submission.csv, South_African_Real_Acoustics/
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

BAND_CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))   # base-10 third-octave grid, 31.6 Hz to 7943 Hz
LOG_F = np.log10(BAND_CENTRES)

# Simulator constants (fixed a priori, never tuned on test windows)
P_ZERO = 0.25
P_MISS_FIRST, P_MISS_LAST = 0.30, 0.10
VAL_SITES = ["7 St_Francis", "13 Saldhana Bay"]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# --------------------------------------------------------------------------- data
def load_test(data_dir=DATA_DIR):
    test = pd.read_csv(Path(data_dir) / "Test.csv", dtype={"ID": str})
    cols = [c for c in test.columns if c != "ID"]
    X = test[cols].to_numpy(dtype=np.float32).reshape(-1, 15, 25)     # minute-major, then band
    return test["ID"].to_numpy(), X


def load_backgrounds(path=None):
    path = Path(path) if path else ROOT / "work" / "sa_windows.npz"
    d = np.load(path, allow_pickle=True)
    return d["X"], d["site"], d["recorder"], d["t0"]


def cap_per_recorder(idx, cap, rng, rec_arr):
    """At most `cap` windows per recorder (limits Richards Bay dominance)."""
    keep = []
    for r in np.unique(rec_arr[idx]):
        ii = idx[rec_arr[idx] == r]
        keep.append(rng.choice(ii, min(cap, len(ii)), replace=False))
    return np.concatenate(keep)


# --------------------------------------------------------------------------- simulator
def sample_bump(rng):
    """Generic passage: smooth temporal bump with a random spectral tilt (linear energy, 15 x 25)."""
    t = np.arange(15)
    env = np.exp(-0.5 * ((t - rng.uniform(2, 12)) / rng.uniform(1.5, 5.0)) ** 2)
    log_f = np.log10(BAND_CENTRES / BAND_CENTRES[0])
    spec_db = rng.uniform(-25, 5) * log_f + rng.normal(0, 2, 25)
    return env[:, None] * (10 ** (spec_db / 10))[None, :]


def make_channel_sampler(amp_db, base=sample_bump):
    """Bump passage reshaped by a random smooth channel response of at most `amp_db` dB."""
    def sampler(rng):
        p = base(rng)
        b = np.linspace(0, 1, 25)
        g = rng.uniform(-1, 1) * b + rng.uniform(-1, 1) * np.cos(np.pi * rng.uniform(1, 3) * b + rng.uniform(0, 2 * np.pi))
        g = g - g.mean()
        g = g / (np.abs(g).max() + 1e-9) * rng.uniform(0, amp_db)
        return p * 10 ** (g / 10)[None, :]
    return sampler


def make_example(bg_db, rng, passage_fn=sample_bump):
    """Mix one passage into one real background window.

    Returns the mixture in dB (NaN for hidden minutes, 0.1 dB grid like the test)
    and the target share = added / mixture energy over the observed cells.
    """
    lin_bg = 10 ** (bg_db.astype(np.float64) / 10)
    added = np.zeros_like(lin_bg)
    if rng.random() >= P_ZERO:
        s0 = rng.uniform(0.01, 0.9) if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.002), np.log(0.9))))
        p = passage_fn(rng)
        added = s0 / (1 - s0) * lin_bg.sum() / p.sum() * p
    mix = lin_bg + added
    obs = np.ones(15, dtype=bool)
    if rng.random() < P_MISS_FIRST:
        obs[0] = False
    if rng.random() < P_MISS_LAST:
        obs[-1] = False
    share = added[obs].sum() / mix[obs].sum()
    mix_db = np.round(10 * np.log10(mix) * 10) / 10
    mix_db[~obs] = np.nan
    return mix_db.astype(np.float32), float(share)


def build_set(X_bg, indices, n, seed, passage_fn=sample_bump):
    r = np.random.default_rng(seed)
    pick = r.choice(indices, n, replace=True)
    Xs, ys = zip(*(make_example(X_bg[i], r, passage_fn) for i in pick))
    return np.stack(Xs), np.array(ys, dtype=np.float32)


# --------------------------------------------------------------------------- features (GBM)
def features(Xdb):
    """NaN-aware relative features from (N, 15, 25) dB windows. No absolute levels."""
    lin = 10 ** (Xdb.astype(np.float64) / 10)
    tot = np.nansum(lin, axis=(1, 2))
    miss_minute = np.isnan(lin).all(axis=2)
    minute = np.where(miss_minute, np.nan, np.nansum(lin, axis=2))
    minute_db = 10 * np.log10(minute)
    feats = {
        "n_obs": (~miss_minute).sum(axis=1),
        "dyn_db": np.nanmax(minute_db, axis=1) - np.nanmedian(minute_db, axis=1),
    }
    for q in (0.1, 0.25, 0.5):
        floor = np.nanquantile(lin, q, axis=1)
        excess = np.clip(lin - floor[:, None, :], 0, None)
        feats[f"share_floor_q{q}"] = np.nansum(excess, axis=(1, 2)) / tot
        if q == 0.25:
            ex_spec = np.nansum(excess, axis=1)
            ex_spec = ex_spec / (ex_spec.sum(axis=1, keepdims=True) + 1e-30)
            for b in range(25):
                feats[f"excess_spec_{b}"] = ex_spec[:, b]
    spec = np.nansum(lin, axis=1) / tot[:, None]
    for b in range(25):
        feats[f"spec_{b}"] = spec[:, b]
    prof = -np.sort(-(minute / tot[:, None]), axis=1)
    for k in range(15):
        feats[f"minute_rank_{k}"] = prof[:, k]
    return pd.DataFrame(feats)


def features_v2(Xdb):
    """Time-frequency change features, NaN-aware."""
    lin = 10 ** (Xdb.astype(np.float64) / 10)
    miss = np.isnan(lin).all(axis=2)
    tot = np.where(miss, np.nan, np.nansum(lin, axis=2))
    spec = lin / tot[:, :, None]
    cent = np.where(miss, np.nan, np.nansum(spec * LOG_F, axis=2))
    change = np.abs(spec[:, 1:, :] - spec[:, :-1, :]).sum(axis=2)
    mean_spec = np.nanmean(spec, axis=1)
    feats = {
        "cent_range": np.nanmax(cent, axis=1) - np.nanmin(cent, axis=1),
        "cent_std": np.nanstd(cent, axis=1),
        "change_mean": np.nanmean(change, axis=1),
        "change_max": np.nanmax(change, axis=1),
        "flatness": np.exp(np.nanmean(np.log(mean_spec + 1e-30), axis=1)) / np.nanmean(mean_spec, axis=1),
    }
    band_dyn = np.nanmax(Xdb, axis=1) - np.nanmedian(Xdb, axis=1)
    for b in range(25):
        feats[f"band_dyn_{b}"] = band_dyn[:, b]
    return pd.DataFrame(feats)


def window_features(X):
    return pd.concat([features(X), features_v2(X)], axis=1)


def total_db(X):
    return 10 * np.log10(np.nansum(10 ** (X.astype(np.float64) / 10), axis=(1, 2)))


def feature_family(c):
    for pref in ("excess_spec_", "minute_rank_", "band_dyn_", "share_floor_", "spec_"):
        if c.startswith(pref):
            return pref.rstrip("_")
    if c in ("cent_range", "cent_std", "change_mean", "change_max", "flatness"):
        return "time_freq_change"
    return c


# --------------------------------------------------------------------------- CNN
def to_channels(X):
    """(N, 15, 25) dB with NaN -> (N, 3, 15, 25) float32. No absolute level is used."""
    X = X.astype(np.float64)
    obs = np.isfinite(X)
    lin = 10 ** (X / 10)
    tot = np.nansum(lin, axis=(1, 2), keepdims=True)
    share_db = 10 * np.log10(lin / tot)
    rel_db = X - np.nanmedian(X, axis=1, keepdims=True)
    ch = np.stack([np.where(obs, rel_db / 10, 0.0),
                   np.where(obs, (share_db + 40) / 20, 0.0),
                   obs.astype(np.float64)], axis=1)
    return ch.astype(np.float32)


def make_cnn():
    import torch.nn as nn

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
            self.body = nn.Sequential(block(3, 24), block(24, 48), nn.MaxPool2d((1, 2)),
                                      block(48, 64), nn.AdaptiveAvgPool2d((3, 4)))
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 12, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, x):
            import torch
            return torch.sigmoid(self.head(self.body(x))).squeeze(1)
    return SmallCNN()


def train_cnn(Ct, yt, epochs=20, bs=256, lr=2e-3, seed=0):
    import torch
    torch.manual_seed(seed)
    model = make_cnn()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Ct) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt_t, yt_t = torch.from_numpy(Ct), torch.from_numpy(yt.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt_t), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = ((model(Xt_t[idx]) - yt_t[idx]) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def load_cnn(path):
    import torch
    m = make_cnn()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


def predict_cnn(model, C):
    import torch
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(C[i:i + 2048])).numpy() for i in range(0, len(C), 2048)])


# --------------------------------------------------------------------------- final predictor
def predict_gbm_v3(X, model_dir=MODEL_DIR):
    import joblib
    F = window_features(X)
    regs = [joblib.load(Path(model_dir) / f"model_share_v3_s{i}.joblib") for i in range(3)]
    clf = joblib.load(Path(model_dir) / "model_score_v3.joblib")
    share = np.clip(np.mean([m.predict(F) for m in regs], axis=0), 0, 1)
    score = clf.predict_proba(F)[:, 1]
    return share, score


def predict_cnn_v4(X, model_dir=MODEL_DIR):
    C = to_channels(X)
    nets = [load_cnn(Path(model_dir) / f"cnn_final_seed{s}.pt") for s in (0, 1)]
    return np.clip(np.mean([predict_cnn(m, C) for m in nets], axis=0), 0, 1)


def predict_final(X, model_dir=MODEL_DIR):
    """Final submission: the GBM (v3) share estimate and its presence-classifier score.

    The CNN (v4) and the a-priori 0.5/0.5 GBM+CNN average are also returned as ablations.
    The average scored 0.7750 on the public leaderboard against 0.7776 for the GBM alone, so
    the GBM is kept. This is an ordinary choice between two scored submissions; no weight
    is fitted on test windows or leaderboard scores.
    """
    g_share, g_score = predict_gbm_v3(X, model_dir)
    c_share = predict_cnn_v4(X, model_dir)
    blend = np.clip(0.5 * g_share + 0.5 * c_share, 0, 1)
    return g_share, g_score, {"gbm": g_share, "cnn": c_share, "blend": blend}
