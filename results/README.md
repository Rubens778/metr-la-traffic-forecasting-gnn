# Result files

Start with `results_table.md`. `python aggregate.py` writes it again from the other files here, without a model or a GPU.

| File | Content | Written by |
|---|---|---|
| `results_table.md`, `results_table.csv`, `comparisons.csv` | All tables, paired differences and notes | `aggregate.py` |
| `frozen_runs.json` | Selected model and checksums, fixed before the test | `freeze.py` |
| `test_metrics.json`, `test_daily_errors.csv`, `test_log.jsonl` | The one test evaluation | `evaluate.py` |
| `baselines.json` | Simple baselines on the test set | `baselines.py` |
| `published.json` | Numbers copied from papers | by hand |
| `validation_hidden_sensors.json` | Hidden sensors, same fill for every model (validation) | `scripts/hidden_sensors.py` |
| `error_groups.csv`, `error_sensors.csv`, `forecast_day.csv` | Saved test errors split into groups; data of one figure | `scripts/error_groups.py` |
| `training/` | Settings, learning curves, scores and checksums of all 18 runs; `evaluate.log` | `scripts/training_record.py` |

The checkpoints (`runs/`) and the test forecasts (`predictions/`) are too large for git and are not in the repository.

## Check the committed results
```bash
pip install -r requirements-dev.txt
python -m pytest                    # invented data, no GPU
python baselines.py --check         # recomputes the simple baselines
python aggregate.py                 # git diff shows no change afterwards
```
With the original checkpoints in `runs/`, `python evaluate.py --check` compares their checksums and validation scores with
`frozen_runs.json`. It does not load the test set. On a CPU it takes about 45 minutes.

## Train the models yourself
The committed results stay untouched if you use another results folder. `freeze.py` and `evaluate.py` refuse to work in
`results/`, because the test set has already been scored there.
```bash
python train.py --config gwn stt stt_profile stt_missing stt_both --seed 1 2 3        # GPU, about 7 hours on an RTX 3090
python freeze.py --reference gwn stt --candidates stt stt_profile stt_missing stt_both --ensemble --results results_rerun
python evaluate.py --results results_rerun --predictions predictions_rerun
python scripts/hidden_sensors.py --results results_rerun                              # optional
python scripts/error_groups.py --results results_rerun --predictions predictions_rerun      # optional
python scripts/training_record.py --results results_rerun                             # optional
python aggregate.py --results results_rerun
```
A quick check of the training code on a laptop CPU, about 3 minutes. `freeze.py` refuses such shortened runs:
```bash
python train.py --config gwn stt_missing --seed 1 --device cpu --epochs 1 --max-batches 2 --runs runs_smoke
```
