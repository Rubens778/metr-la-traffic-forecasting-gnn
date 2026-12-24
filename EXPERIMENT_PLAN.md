# Experiment plan

Written on 2026-12-24, before any full training run and before any trained model was scored on the test set.
Later changes go in the section "Changes" with date and reason; the text above it stays as it is.

## Questions
1. Does our Graph WaveNet reproduce the published one (test MAE 2.69 / 3.07 / 3.53 at 15 / 30 / 60 minutes)?
2. How much does a spatio-temporal transformer improve on it with the same data and protocol?
3. Do our two ideas improve the transformer, alone or together?

## Configurations
| Name | Backbone | Idea 1: calendar-profile residual | Idea 2: missing-aware inputs | Inputs besides speed |
|---|---|---|---|---|
| `gwn` | Graph WaveNet, authors' settings | no | no | time of day |
| `stt` | STAEformer-style transformer | no | no | time of day, day of week |
| `stt_profile` | same | yes | no | + weekly profile at the target times |
| `stt_missing` | same | no | yes | + observed flag, profile in place of missing inputs |
| `stt_both` | same | yes | yes | all of these |

- Idea 1: the network predicts a correction to the sensor's usual speed at the target time, with a learned weight
  between 0 and 1 for each sensor and horizon. Training windows use a profile that leaves out their own week.
- Idea 2: missing inputs are replaced by the profile and flagged. In training, 30% of the windows also lose a random
  0-50% of the sensors, and 10% lose all sensors for a block of 1-12 steps. These rates are fixed now, not tuned.
- The ablation files in `configs/` differ from `stt.toml` only in the two switches.
- All settings are fixed now. There is no hyperparameter search. The transformer settings come from the STAEformer
  paper where it states them; the others are listed in `src/models/st_transformer.py` and `configs/stt.toml`.
- Known difference between backbones: the transformer uses day of week, the reference Graph WaveNet does not. If money
  remains, `gwn_dow` (3 seeds) separates the two effects. Until then, question 2 is about "backbone plus day of week".

## Protocol
- Data, split (70/10/20 in time), windows and masked metrics are those of DCRNN and Graph WaveNet.
- `train.py` cuts the data after the last validation target, so a training run cannot read the test period.
- Each run keeps the epoch with the lowest validation MAE (mean of the 12 steps).
- Graph WaveNet: up to 100 epochs, stops after 20 without improvement. Transformer: 30 epochs with a cosine
  learning rate, stops after 10 without improvement.
- Seeds 1, 2, 3 for every reported configuration.

## Selection, and the one use of the test set
- The final model is the transformer variant with the lowest validation MAE, averaged over the 12 steps and over the
  seeds of the budget tier below. `freeze.py` applies this rule and records the SHA-256 of every checkpoint.
- `evaluate.py` then scores the test set once, for `gwn`, `stt` and the selected variant, all seeds. Variants that are
  not selected are reported on validation only.
- Named in advance and reported on its own line: the mean forecast of the selected variant's 3 seeds. It is compared
  with single models only with a note that it costs three trainings.
- Also in that single evaluation: the purged test set, and the robustness test with 10 / 30 / 50% of the input sensors
  hidden. `stt_missing` and `stt_both` were trained with hidden sensors, so an advantage there is expected.

## What counts as an improvement
Model A is better than model B if the difference of their 3-seed mean MAE (12 steps) is larger than the seed spread:
the larger of the two ranges (highest minus lowest seed). Otherwise the result is "no clear difference".
- The effect of each idea is judged on validation. The final comparison with `gwn` and `stt` is judged on test, with the
  paired day-bootstrap interval of `aggregate.py` beside it.
- With fewer than 3 seeds we report the numbers and make no claim.
- Differences below about 0.05 mph from published results count as equal: papers differ by that much for one model.
- If the ideas do not help, that is the result, and the README says so.

## Timing gate and budget
Total for this phase: $5, hard cap $5.50, RTX A5000 at $0.27 per hour (RunPod price page, 2026-12-24).
Before any run, 200 training steps of `gwn` and `stt_both` are timed on the GPU. Let s be the forecast seconds per
transformer epoch, validation included.

| s | Tier | Runs |
|---|---|---|
| up to 130 | full | `gwn`, `stt` and the three variants, 3 seeds each (15 runs) |
| 130 to 200 | reduced | seed 1 of all five; the rule above on seed 1; then seeds 2 and 3 of `gwn`, `stt` and the selected variant |
| over 200 | fallback | `gwn` and the 2 x 2 ablation on `gwn_dow` (Graph WaveNet with day of week), seed by seed |

The fallback can cost slightly more than $5 if no Graph WaveNet run stops early, so its third seed is started only if
the money left covers it. If two runs at a time finish more epochs per hour than one, they are run in pairs, and s is
then half of the seconds per epoch that each of the two shows.

With another GPU price p, s is multiplied by p / 0.27 before reading the table. The audit's gate was 140 seconds for
360 transformer epochs. The reduced tier needs at most 240, so it stays inside the budget up to 200 seconds.

## Order of runs
Seed by seed, so that a stop leaves a complete comparison on the seeds finished so far:
1. Seed 1: `gwn`, `stt`, `stt_both`, `stt_profile`, `stt_missing`
2. Seed 2, same order. 3. Seed 3, same order.
4. `gwn_dow`, 3 seeds, only if at least $1.20 of the $5 is left.

If money runs out inside a seed, that seed is dropped for the selection. Going from the full to the reduced tier is
allowed only between seeds, for reasons of cost and not of scores. A run stopped by its time limit is reported as such;
a run that ends with NaN is reported as failed and not replaced by another seed.

## Changes
1. 2026-12-24, before any run had finished. GPU: RTX 3090 (community cloud, $0.22 per hour) instead of RTX A5000, which
   was not in stock. Timing gate: 55 s per `stt_both` epoch and 18 s per `gwn` epoch, so s = 45 and the tier is "full".
   Two runs at a time on one GPU gave no gain, so each GPU trains one model at a time.
2. 2026-12-24, before any run had finished. Order: two identical machines work at the same time, one on seeds 1 and 3,
   the other on seed 2 and then `gwn_dow`. All configurations of one seed run on the same machine, in the planned order.
   Reason: half the waiting time at the same price. Code commit 8d5464f, torch 2.15.0+cu132 and driver 580.65.06 on both.
