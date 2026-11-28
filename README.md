# Underwater Vessel Noise Challenge

Solution to the Zindi [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge).

**The task.** Each test window is 15 minutes of underwater sound summarised as 15 one-minute rows × 25 third-octave bands (31.6 Hz to 7.9 kHz, in dB). Some windows contain a vessel passage that was added on purpose. The model has to predict `share_added_vessel`, the fraction of the window's linear energy that comes from that addition. The score is `1 − RMSE`.

**The difficulty.** No labelled training data is provided. The only real data are about 1.7 million minutes of unlabelled recordings from South African stations. Those recordings already contain natural noise, including real ships. So the model must learn to estimate an *added* share without ever seeing a real labelled example.

## Results

| | score (1 − RMSE) |
|---|---|
| **Final model (GBM v3), public leaderboard** | **0.7776** |
| GBM v3, simulated mixtures, 5-fold CV on held-out recorders | 0.878 ± 0.019 |
| Received-energy baseline, same CV | 0.724 |
| Constant zero, same CV | 0.645 |

The model scores 0.878 on held-out simulated data but only 0.778 on the public leaderboard. Explaining that gap is the main finding of this work (see [Key findings](#key-findings)).

## Approach

**1. Real backgrounds.** We cut the released station files into **87,517 clean, non-overlapping 15-minute windows**. Cleaning removes only technical artefacts: quality-flagged rows, sentinel values and start-up minutes. Natural transients are kept, because an unlabelled window is not a guaranteed negative.

**2. Simulator.** We build training examples by adding a synthetic passage *P* to a real background *B* in linear energy:

```
M = B + s/(1−s) · ΣB/ΣP · P
```

- *s* is the target share. 25 % of examples have *s* = 0. The rest draw *s* half from a uniform distribution on [0.01, 0.9] and half from a log-uniform distribution on [0.002, 0.9].
- *P* is a smooth bump in time (centre 2–12 min, width 1.5–5 min) with a random spectral tilt and 2 dB band jitter.
- Missing minutes are reproduced (first minute missing in 30 % of examples, last minute in 10 %), and values are rounded to the 0.1 dB grid of the inputs.
- The label is recomputed exactly like the challenge target, on observed cells only.

All simulator constants were fixed before seeing any leaderboard score.

**3. Model.**
- **Features:** 100 NaN-aware *relative* time-frequency features, with no absolute level. Examples: energy above each band's floor, the per-band rise from median to peak, the sorted minute-energy profile, spectral centroid and change.
- **Share:** the average of 3 `HistGradientBoostingRegressor` models (seeds 0–2), trained on 40,000 simulated mixtures.
- **`score_added_vessel`:** the output of a `HistGradientBoostingClassifier` trained to detect presence.

**Feature importance.** Measured by permutation on held-out stations; the score is how much RMSE increases when the family is shuffled:

| feature family | RMSE increase |
|---|---|
| `share_floor` (energy above band floor) | 0.071 |
| `excess_spec` (spectral shape of that excess) | 0.066 |
| `time_freq_change` | 0.055 |
| `minute_rank` (sorted minute energy) | 0.043 |
| `band_dyn` (peak − median per band) | 0.035 |
| `spec` (plain band shares) | 0.012 |

## Key findings

**1. The leaderboard rewards caution.** A CNN that predicts almost zero everywhere (mean 0.016) still scores 0.759. Across our eight scored submissions, **the higher the mean prediction, the lower the score**:

| submission | mean predicted share | public 1 − RMSE |
|---|---|---|
| v3 GBM, 100 features **(final)** | 0.141 | **0.7776** |
| v10 GBM + CNN average (weight fixed a priori) | 0.079 | 0.7750 |
| v8 GBM + dropout augmentation | 0.156 | 0.7716 |
| v0 GBM, 70 features | 0.184 | 0.7608 |
| v4 CNN | 0.016 | 0.7592 |
| v7 CNN, mixture of passage simulators | 0.313 | 0.7079 |
| v6 max of two CNNs | 0.325 | 0.6885 |
| v9 GBM trained on real VTUAD passages | 0.355 | 0.6783 |

**2. Test backgrounds contain natural vessels.** Rectangular blocks louder than 15 dB appear in 24 % of test windows, against 0.8 % of the released backgrounds. Yet the scored target is small on average. So most of the visible transient energy in the test belongs to the *backgrounds*, which come from withheld stations and periods, and not to the scored addition. A model that attributes every transient to the addition is wrong exactly where real traffic is frequent. This is also why training on real vessel recordings (v9) made the score worse.

**3. On real data, the index is not a vessel detector.** We ran the model on all real windows, where the true added share is 0. The median prediction is low (about 0.03), but the highest predictions come mainly from:
- recorder dropouts: 41 % of the top-1 % windows, against 10 % of the rest;
- deployment edges: 20 % of the top-1 % windows, against 10 % of the rest.

They do not come from identifiable passages. A counterfactual test confirms it: lowering 3 minutes of a real background by 20 dB raises the mean prediction from 0.076 to 0.267. The write-up reports this as a documented failure mode.

**4. Pressure maps are relative only.** We map the index by station and month, with 95 % confidence intervals from a bootstrap over whole days. Across cells, the index is independent of received level (Spearman −0.04). We claim no physical pressure, because the recorders are not calibrated, and no spatial interpolation, because the stations are 100–1,000 km apart.

<p align="center">
  <img src="final_submission/outputs/figures/map_index_station_month.png" width="85%" alt="Relative vessel-activity index by station, recorder and month">
</p>
<p align="center">
  <img src="final_submission/outputs/figures/controls_dose_dropout.png" width="85%" alt="Dose-response on held-out backgrounds and dropout counterfactual">
</p>

## Repository layout

```
.
├── final_submission/            reproducible package (start here)
│   ├── common.py                features, simulator, models, final predictor
│   ├── 01_build_windows.py      station parquet files -> 87,517 clean 15-min windows
│   ├── 02_train.py              trains the GBM (deterministic) and the CNN ablation
│   ├── 03_predict.py            inference with the submitted weights -> submission CSV
│   ├── 04_realdata_analysis.py  hold-out CV, baselines, ablations, controls, pressure maps
│   ├── 05_build_report.py       builds the write-up PDF
│   ├── models/                  submitted weights (5.5 MB)
│   └── outputs/                 submissions, figures, tables, analysis.json, writeup.pdf
├── eda.ipynb                    exploratory data analysis
├── notebook.ipynb               development notebook (simulator and model iterations)
└── submission_notebook.ipynb    notebook used for the leaderboard submissions
```

## Reproduce

**1. Install the dependencies.** Python 3.13; exact versions are in [final_submission/requirements.txt](final_submission/requirements.txt).

```bash
pip install -r final_submission/requirements.txt
```

**2. Get the data.** It is not included in this repository. Download it from the competition page and put it next to `final_submission/`:

```
<repo>/
├── Test.csv
├── sample_submission.csv
├── South_African_Real_Acoustics/    (acoustics/*.parquet, stations.csv, ...)
└── final_submission/
```

**3. Run the scripts.**

```bash
cd final_submission
python 03_predict.py              # ~2 min: reproduces the submission from the provided weights
python 01_build_windows.py        # ~3 min: rebuilds the real background windows
python 02_train.py                # GBM ~25 min (deterministic), CNN ~35 min, CPU only
python 04_realdata_analysis.py    # ~80 min on 8 cores (--resume reuses cached CV and predictions)
python 05_build_report.py         # write-up PDF
```

Reproducibility checks:
- Rebuilding the windows gives an array identical to the one used for training.
- Retraining the GBM reproduces the submitted predictions exactly (maximum difference 0.0).
- `03_predict.py` matches the files scored on the leaderboard to within 1e-16.

Reference hardware: an 8-core laptop CPU, Windows 11, no GPU. Inference peaks at about 0.7 GB of memory.

## Rules compliance

- The test windows are used **for inference only**. Nothing is fitted, tuned, calibrated or pseudo-labelled on them.
- The leaderboard was used only to choose between already-trained submissions, never to fit weights or per-window values.
- **The final model uses no external data**: no external audio, no AIS data and no pretrained model. Two external datasets were tried only in exploratory versions and are declared on the challenge discussion board:
  - VTUAD v1.3.2 ([Zenodo](https://doi.org/10.5281/zenodo.23037895), CC BY 4.0, data from Ocean Networks Canada);
  - three HearMyShip sample recordings.

## Limitations

- Real data have **no verified labels**, so every accuracy number except the leaderboard comes from simulation.
- The model estimates a coherent transient in excess of the background. It **cannot tell an added passage from a natural one**.
- Dropouts and low levels at the end of a deployment inflate the index.
- Confirming vessel identity would require AIS data aligned to UTC, harbour movement logs or the original audio. Absolute pressure would require recorder calibration.

## Acknowledgements

South African real acoustic measurements from SAEON, SANBI and the SA URN Consortium, released for this challenge and used under its terms. Challenge organised by the French Embassy in South Africa on Zindi.
