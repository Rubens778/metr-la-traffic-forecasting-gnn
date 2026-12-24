"""Model inputs derived from METR-LA without letting any target value reach them.

Weekly calendar profile: the usual speed of each sensor at each (day of week, 5-minute slot), in mph.
It is known in advance for any future time, so a model may read it at the TARGET rows of a window.
That is only safe if the profile does not contain the targets themselves:

- Every profile is estimated from the training input rows only (0 .. last training anchor, the same
  rows as the scaler). Validation and test targets are all later. `profile_eval` uses all these rows.
- `profile_train` leaves out, for each row, its own calendar week (Monday to Sunday) and also the
  neighbouring week if a training window that contains the row can have targets there. This matters
  near midnight on Sunday: smoothing makes Sunday 23:55 borrow from Monday 00:00 of the next week.
- The weeks are removed before anything else is computed, so the smoothing and all fallback levels
  are built from the remaining weeks too.

The two profiles differ on the same row. Rows near a boundary are used by two splits, so choose the
array by the split of the WINDOW (`profile_for_split`, `filled_for_split`), never by the row number.

At target rows a model may read only the profile and the calendar features. `speed_scaled`, `observed`
and `speed_filled_*` describe the reading itself and must be indexed at input rows only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data import HORIZON, SEQ_LEN, MetrLA

SLOTS_PER_DAY = 288
SLOTS_PER_WEEK = 7 * SLOTS_PER_DAY
# Chosen by the leave-week-out MAE on the training rows (grid: 0,1,2,3,5 slots x 1,5,15 readings).
SMOOTH = 2        # average over +-2 slots (25 minutes)
PRIOR = 1.0       # weight of each fallback level, in readings
SPLITS = ("train", "val", "test")


@dataclass
class Features:
    speed_scaled: np.ndarray         # (T, N) float32, z-scored speed, missing = scaled 0 as in DCRNN
    observed: np.ndarray             # (T, N) float32, 1 = real reading, 0 = missing
    time_in_day: np.ndarray          # (T,) float32 in [0, 1)
    slot_in_day: np.ndarray          # (T,) int64, 0..287
    day_of_week: np.ndarray          # (T,) int64, 0 = Monday .. 6 = Sunday
    profile_eval: np.ndarray         # (T, N) float32 mph, for validation and test windows
    profile_train: np.ndarray        # (T, N) float32 mph, for training windows
    speed_filled_eval: np.ndarray    # (T, N) float32, speed_scaled with missing = scaled profile_eval
    speed_filled_train: np.ndarray   # (T, N) float32, speed_scaled with missing = scaled profile_train

    def profile_for_split(self, split: str) -> np.ndarray:
        return self.profile_train if _is_train(split) else self.profile_eval

    def filled_for_split(self, split: str) -> np.ndarray:
        return self.speed_filled_train if _is_train(split) else self.speed_filled_eval


def _is_train(split: str) -> bool:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return split == "train"


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Sum over +-width slots along axis 0, wrapping around the end."""
    return sum(np.roll(x, k, axis=0) for k in range(-width, width + 1))


def weekly_profile(readings: np.ndarray) -> np.ndarray:
    """(weeks, 2016, N) mph with 0 = missing -> (2016, N) profile.

    Each level is a mean of readings pulled towards a coarser level, which counts as PRIOR readings:
    network mean -> sensor mean -> sensor's weekday or weekend day -> sensor's weekly slot.
    A slot with many readings keeps its own mean; a thin or empty slot falls back smoothly.
    """
    total = readings.sum(0, dtype=np.float64)
    count = (readings != 0).sum(0).astype(np.float64)

    def shrink(tot, cnt, prior):
        return (tot + PRIOR * prior) / (cnt + PRIOR)

    sensor = shrink(total.sum(0), count.sum(0), total.sum() / count.sum())          # (N,)
    days_tot = total.reshape(7, SLOTS_PER_DAY, -1)
    days_cnt = count.reshape(7, SLOTS_PER_DAY, -1)
    day_level = np.empty_like(days_tot)
    for days in (slice(0, 5), slice(5, 7)):
        day_level[days] = shrink(_smooth(days_tot[days].sum(0), SMOOTH),
                                 _smooth(days_cnt[days].sum(0), SMOOTH), sensor)
    return shrink(_smooth(total, SMOOTH), _smooth(count, SMOOTH), day_level.reshape(total.shape))


def build_features(d: MetrLA) -> Features:
    T = len(d.speed)
    slot_in_day = np.asarray(d.index.hour * 12 + d.index.minute // 5, dtype=np.int64)
    day_of_week = np.asarray(d.index.dayofweek, dtype=np.int64)
    week_slot = day_of_week * SLOTS_PER_DAY + slot_in_day
    # Calendar week number, starting on Monday; the first week of the file is week 0.
    days = (d.index.values.astype("datetime64[D]") - d.index.values[0].astype("datetime64[D]")).astype(np.int64)
    week = (days + day_of_week[0]) // 7

    # Training readings arranged as (week, slot of the week, sensor); each cell is at most one row.
    n_fit = d.t_train[-1] + 1
    readings = np.zeros((week[n_fit - 1] + 1, SLOTS_PER_WEEK, d.speed.shape[1]), dtype=np.float32)
    readings[week[:n_fit], week_slot[:n_fit]] = d.speed[:n_fit]

    profile_eval = weekly_profile(readings)[week_slot].astype(np.float32)

    # A window with row r inside t-11 .. t+12 has targets between r-11 and r+23. Leave out all their weeks.
    rows = np.arange(T)
    first = week[np.maximum(rows - (HORIZON - 1), 0)]
    last = week[np.minimum(rows + SEQ_LEN + HORIZON - 1, T - 1)]
    fit_weeks = np.arange(len(readings))
    profile_train = np.empty_like(profile_eval)
    for a, b in np.unique(np.stack([first, last], 1), axis=0):
        use = (first == a) & (last == b)
        keep = (fit_weeks < a) | (fit_weeks > b)
        profile_train[use] = weekly_profile(readings[keep])[week_slot[use]]

    speed_scaled = d.scaler.transform(d.speed).astype(np.float32)
    seen = d.speed != 0
    return Features(
        speed_scaled=speed_scaled,
        observed=seen.astype(np.float32),
        time_in_day=d.time_in_day.astype(np.float32),
        slot_in_day=slot_in_day,
        day_of_week=day_of_week,
        profile_eval=profile_eval,
        profile_train=profile_train,
        speed_filled_eval=np.where(seen, speed_scaled, d.scaler.transform(profile_eval)).astype(np.float32),
        speed_filled_train=np.where(seen, speed_scaled, d.scaler.transform(profile_train)).astype(np.float32),
    )
