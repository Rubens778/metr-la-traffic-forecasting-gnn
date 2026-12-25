# Traffic speed forecasting on METR-LA

**Question.** How well can the speed at 207 road sensors in Los Angeles be forecast for the next hour, and does it help to tell the model which readings are missing?

**Answer.** I trained Graph WaveNet, a well-known model for this data, and compared it with a transformer. The transformer with missing-aware inputs lowers the mean absolute error (MAE) over the next hour from 3.05 to 2.90 mph, about 5%. It is better on all 24 test days. Three quarters of this gain come from the published transformer design, one quarter from my own change to the inputs.

Test set, error in miles per hour (MAE; lower is better):

| Model | 15 min | 30 min | 60 min |
|---|---|---|---|
| Last observed value | 3.49 | 4.20 | 5.36 |
| Graph WaveNet, trained here | 2.70 | 3.09 | 3.54 |
| Transformer, trained here | 2.65 | 2.96 | 3.35 |
| **Transformer with missing-aware inputs** | **2.62** | **2.93** | **3.30** |
| *Graph WaveNet, published (2019)* | *2.69* | *3.07* | *3.53* |
| *STAEformer, published (2023)* | *2.65* | *2.97* | *3.34* |
| *D2STGNN, published (2022)* | *2.56* | *2.90* | *3.35* |

<sub>My models: mean of 3 training runs with different random seeds. Rows in italics are copied from the papers. RMSE, MAPE, DCRNN and all details are in [results/results_table.md](results/results_table.md).</sub>

**This is not a new record.** D2STGNN is better at 15 and 30 minutes, and lower errors at 60 minutes have been published. Papers differ by up to about 0.05 mph for the same model, so smaller gaps to a published number mean nothing.

<img src="figures/mae_by_horizon.png" width="760" alt="Test error of three models of this project and four published models at 15, 30 and 60 minutes. The missing-aware transformer is close to STAEformer and D2STGNN.">

## What is mine and what is not

| Part | Source |
|---|---|
| Graph WaveNet | Port of the authors' code (MIT licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) |
| Transformer | Written from the text of the STAEformer paper. The design is theirs |
| Missing-aware inputs with random hiding in training | My idea for this project. It helped |
| Calendar-profile residual | My idea for this project. No clear improvement |
| Training, evaluation and statistics | This project |

**Missing-aware inputs.** About 8% of the readings are missing, and the standard data show them as 0 mph. The model gets the sensor's usual speed at that time of the week instead, and a flag that says "this value was missing". In training, more sensors are hidden at random, so the model learns to work without them.

**Calendar-profile residual.** The model predicts the difference from the sensor's usual speed instead of the speed.

## How sure is the result?

Difference in test MAE over the 12 forecast steps, in mph. Negative means that the first model is better.

| Comparison | Difference | 95% interval | Days better |
|---|---|---|---|
| Transformer, against Graph WaveNet | -0.115 | [-0.139, -0.088] | 23 of 24 |
| Missing-aware, against plain transformer | -0.037 | [-0.058, -0.022] | 21 of 24 |
| **Missing-aware, against Graph WaveNet** | **-0.151** | **[-0.175, -0.128]** | **24 of 24** |

<sub>The intervals come from drawing the 24 test days again 10,000 times.</sub>

- **Day of the week.** The transformer knows the day of the week, Graph WaveNet does not. I trained Graph WaveNet with it too: the validation error did not improve (2.79 against 2.78).
- **Which part of my idea helps?** The filled value, the flag and the random hiding were added together. I did not test them one by one, so I cannot say.
- **The choice was close.** On the validation data, the version with both ideas was as good (2.717 against 2.709). The plan said to take the lowest mean.

## Where it helps, and where it does not

| Test targets | Share | Graph WaveNet | Transformer | Missing-aware |
|---|---|---|---|---|
| Weekday rush hours | 26.8% | 4.12 | 3.89 | 3.85 |
| Night, 22:00 to 05:59 | 31.7% | 2.35 | 2.28 | 2.27 |
| Sensor's last hour complete | 93.6% | 3.00 | 2.89 | 2.87 |
| Sensor's last hour completely missing | 0.8% | 5.48 | 5.17 | 3.90 |
| Sudden slowdown, from 50 mph or more to below 40 | 1.7% | 19.12 | 18.75 | 18.09 |

- **Missing data.** The gain from my idea is largest where readings are missing. With complete inputs it is only about 0.02 mph.
- **Sudden slowdowns.** No model sees them coming. The error there is about 18 mph.
- **One bad sensor.** At sensor 773012 the new model is clearly worse than Graph WaveNet (2.85 against 2.47). Its speeds changed in the last days of the test period, and the transformers adapted less well.

### If sensors fail

I hid half of the sensors from each model on validation data. Only the missing-aware model was trained for this, so the fair comparison gives every model the same help: the usual speed of the sensor instead of 0 mph.

| Half of the sensors hidden | MAE, all sensors | MAE, hidden sensors |
|---|---|---|
| Graph WaveNet, hidden sensors read as 0 mph | 8.27 | 12.42 |
| Graph WaveNet, filled with the usual speed | 3.50 | 3.97 |
| Transformer, filled with the usual speed | 3.28 | 3.68 |
| Missing-aware transformer | 2.92 | 3.07 |
| Usual speed alone, no model | 4.28 | 4.29 |

The simple fill removes most of the loss of Graph WaveNet. The missing-aware model is still the best.

<img src="figures/forecast_day.png" width="760" alt="Observed and forecast speed of one sensor on one day, forecast 60 minutes ahead. Graph WaveNet follows the evening slowdown about an hour late, the missing-aware transformer much sooner. Both are late when the speed recovers.">

*One sensor and one day, chosen by a fixed rule and not by eye.*

## Limits

- **One city, one summer.** The test period is 4 to 27 June 2012. The result says nothing about other cities, seasons or years.
- **Three seeds.** They agree with each other, but three is a small number.
- **Little tuning.** The model settings were fixed in advance for both models. More tuning could change the gap.
- **The test set.** The trained models were chosen on validation data, frozen with checksums, and scored on the test set once. The simple baselines and the models of version 1 had been scored on the same period before.

## Data and method

- **Data.** Speeds every 5 minutes from March to June 2012, the version published with DCRNN. Sources, checks and known problems are in [data/README.md](data/README.md).
- **Task.** The last 60 minutes are used to forecast the next 60.
- **Split.** In time order: 70% training, 10% validation, 20% test, as in DCRNN and Graph WaveNet. Missing targets are not scored.
- **No look ahead.** The usual speeds and the scaling use training data only. In an independent check, all readings after the forecast time were replaced by random numbers, and no forecast changed.
- **Plan.** [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) was pushed to GitHub before the first training run started.
- **Cost.** 18 training runs of about 30 minutes each on rented RTX 3090 cards.

## What was wrong in version 1

The first version of this repository reported an MAE of 2.28 mph. **That number was wrong, and I withdraw it.** Missing readings had been filled in with the help of later readings, and the model was scored on filled values too. It also forecast 15 minutes only. The evaluation was rebuilt from the start.

## How to reproduce

You need Python 3.12. The data are in the repository.

```bash
git clone https://github.com/Rubens778/metr-la-traffic-forecasting-gnn
cd metr-la-traffic-forecasting-gnn
pip install -r requirements-dev.txt
python aggregate.py             # writes the result tables again from the saved scores, no GPU
python baselines.py --check     # computes the simple baselines again
python -m pytest                # tests, about 3 minutes on a laptop
```

Training again needs a GPU, about 7 hours on an RTX 3090 for the 15 main runs. The commands are in [results/README.md](results/README.md). The trained models are too large for git; ask me if you want them.

## Files

```text
train.py, freeze.py, evaluate.py, aggregate.py   training, choice of the model, the one test, tables
baselines.py                                     last value and weekly average
src/                                             data, features, metrics, models
configs/                                         one small file per experiment
scripts/                                         error groups, hidden sensors, figures, training record
results/                                         every score, and the learning curves of all 18 runs
tests/                                           tests, also of the numbers on this page
```

I give no licence for my own code. Code and data from others keep their licences, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
