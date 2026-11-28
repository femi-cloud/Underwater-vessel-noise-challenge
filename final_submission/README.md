# Underwater Vessel Noise Challenge: reproducible solution

Final submission: `outputs/submission_final.csv`, produced by the GBM (v3), which is trained only on the released South African backgrounds.

* **GBM (v3, final)**: 100 relative time-frequency features, 3 seeds of HistGradientBoosting averaged. Public leaderboard 0.7776.
* **CNN (v4, ablation)**: small 3-channel CNN on the 15 x 25 window, 2 seeds averaged. Public leaderboard 0.7592.
* **GBM+CNN average (v10, ablation)**: weight 0.5 fixed a priori. Public leaderboard 0.7750, below the GBM alone, so it is not the final submission.

`score_added_vessel` is the GBM presence classifier output. No external acoustic dataset, AIS data or pretrained model is used by the final models.

## Layout

| file | role |
|---|---|
| `common.py` | features, simulator, CNN, final predictor (shared by all scripts) |
| `01_build_windows.py` | station parquet files -> `work/sa_windows.npz` (87,517 clean 15-min windows) |
| `02_train.py` | trains the GBM (deterministic) and the CNN; writes `models_retrained/` |
| `03_predict.py` | inference only, submitted weights in `models/` -> `outputs/submission_final.csv` (+ CNN and average ablation files) |
| `04_realdata_analysis.py` | hold-out CV, baselines, ablations, pressure maps, controls, figures |
| `05_build_report.py` | builds the write-up PDF from `outputs/` |
| `models/` | submitted weights (5.5 MB) |

## How to run

Put this folder next to the challenge data:

```
<data folder>/
  Test.csv
  sample_submission.csv
  South_African_Real_Acoustics/   (acoustics/*.parquet, stations.csv, ...)
  final_submission/               (this folder)
```

Then run:

```
pip install -r requirements.txt
cd final_submission
python 03_predict.py              # ~2 min: reproduces the submission from the provided weights
python 01_build_windows.py        # ~3 min: rebuild the real background windows
python 02_train.py                # GBM ~25 min (deterministic), CNN ~35 min (CPU)
python 04_realdata_analysis.py    # ~80 min on 8 cores (5-fold CV + CNN fold dominate); --resume reuses saved CV/predictions
python 05_build_report.py         # write-up PDF
```

`03_predict.py` checks its output against the files scored on the leaderboard (if present next to the folder). The maximum absolute difference is 1e-16 for the GBM and the average and 5e-9 for the CNN. Retraining the GBM with `02_train.py` reproduces the submitted GBM predictions to floating-point precision. The CNN is seeded (`torch.manual_seed`, fixed generators). However, the background subset used in the original notebook came from a notebook-global generator, so a CNN retrain gives an equivalent model rather than bit-identical weights. The submitted weights are provided for exact reproduction.

## Environment

Python 3.13.3 on Windows 11, 8 CPU cores, no GPU. Versions are in `requirements.txt`.

| measure | value |
|---|---|
| Inference (1,500 windows, GBM + CNN ablation) | 30-110 s |
| Inference peak memory | about 0.7 GB |
| GBM training (3 seeds + classifier, single process) | 24 min, peak memory 0.8 GB |
| CNN training (2 seeds) | about 36 min |
| Model size | 5.5 MB |

## Rules compliance

* Test windows are used for inference only. Nothing is fitted, tuned, calibrated or pseudo-labelled on them.
* No weight is fitted to leaderboard scores. The leaderboard was only used to choose between already-trained submissions (GBM 0.7776 kept over the a-priori GBM+CNN average 0.7750).
* Simulator constants (share prior, missing-minute rates, passage shapes) are fixed a priori and not derived from the test.
* Seeds: `SEED = 42` for splits, 0/1/2 for the GBM regressors, 0/1 for the CNN.
