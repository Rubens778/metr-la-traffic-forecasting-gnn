# Graph WaveNet on METR-LA: traffic speed forecasting

> **Status:** the evaluation was rebuilt to match the standard benchmark protocol (see "What changed").
> The Graph WaveNet results table will be filled in from `results/` once the GPU runs finish.
> The baseline numbers below are final.

## Task and protocol (standard DCRNN / Graph WaveNet setting)
- **Data:** METR-LA. 207 loop detectors in Los Angeles, 5-minute speeds (mph), March to June 2012.
  The files are the standard ones distributed with DCRNN (Li et al., 2018): `data/METR-LA.h5` and `data/adj_METR-LA.pkl`.
- **Task:** use the past 12 steps (60 min) to predict the next 12 steps. Results are reported at 15, 30 and 60 min (horizons 3, 6 and 12).
- **Split:** chronological 70/10/20 over samples (23,974 / 3,425 / 6,850), the same as DCRNN.
- **Scaling:** z-score fitted on the training inputs only. Predictions are transformed back to mph before any loss or metric is computed.
- **Metrics:** masked MAE, RMSE and MAPE. Zero readings in the ground truth are missing data and are excluded.
- **Model:** a faithful port of the authors' reference code:
  - 4 blocks × 2 layers, gated dilated temporal convolutions, diffusion graph convolution with K = 2.
  - Forward and backward transition matrices plus a self-adaptive adjacency matrix.
  - Masked-MAE loss, Adam with lr 1e-3 and weight decay 1e-4, batch 64, 100 epochs.
  - The checkpoint with the best validation MAE is the one evaluated on test.

## Results (test set, mph; MAE / RMSE / MAPE %)
| Model | 15 min | 30 min | 60 min |
|---|---|---|---|
| Historical average (weekly profile, training data only) | 4.19 / 7.85 / 13.03 | 4.19 / 7.85 / 13.03 | 4.19 / 7.85 / 13.03 |
| Last observed value | 3.49 / 6.39 / 8.60 | 4.20 / 8.01 / 10.83 | 5.36 / 10.28 / 14.49 |
| Graph WaveNet, ours (mean ± std, 3 seeds) | *pending GPU run* | | |
| *Graph WaveNet (Wu et al., 2019, Table 2)* | *2.69 / 5.15 / 6.90* | *3.07 / 6.22 / 8.37* | *3.53 / 7.37 / 10.01* |
| *DCRNN (Li et al., 2018)* | *2.77 / 5.38 / 7.30* | *3.15 / 6.45 / 8.80* | *3.60 / 7.60 / 10.50* |

Our historical average (4.19 / 7.85 / 13.03) is close to the HA reported in the DCRNN paper (4.16 / 7.80 / 13.0).
This is a check that the split, units and masking match the literature.

## Reproduce
```bash
pip install -r requirements.txt
python baselines.py                      # CPU, ~10 s
bash run_runpod.sh                       # GPU: 2 variants x 3 seeds in parallel, then aggregate.py
```

## What changed from the first version of this repository
- **Metrics:** the first version reported metrics on z-scored data (MAE 0.24) and an "mph" MAE scored against imputed targets.
  Both are replaced by masked metrics in mph.
- **Horizon:** the horizon was 15 minutes only. It now runs to 60 minutes, with the standard 15/30/60 breakdown.
- **Imputation:** the "past-only" imputation used pandas time interpolation, which also uses the next valid value.
  That leaked future readings into the inputs. Imputation is removed, as in the reference implementations.
- **Architecture:** it was 2 blocks × 4 layers. It now matches the paper's 4 × 2.
- **Paths:** hard-coded Kaggle paths are removed.
- **Data files:** `.gitattributes` now marks the data as binary. Without it, Windows CRLF conversion corrupts the pickle on checkout.
