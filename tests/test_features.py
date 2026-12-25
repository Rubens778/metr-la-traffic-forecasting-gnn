"""Leakage tests for src/features.py: change readings, rebuild everything, see which inputs move."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import HORIZON, SEQ_LEN, fit_scaler, load_metr_la  # noqa: E402
from src.features import SLOTS_PER_WEEK, build_features, weekly_profile  # noqa: E402

FIRST_MONDAY = 4 * 288      # the file starts on Thursday 1 March 2012


@pytest.fixture(scope="module")
def d():
    full = load_metr_la()
    speed = full.speed[:, ::20].copy()          # 11 sensors keep the repeated rebuilds fast
    return replace(full, speed=speed, scaler=fit_scaler(speed, full.t_train))


@pytest.fixture(scope="module")
def f(d):
    return build_features(d)


def perturb(d, rows, refit_scaler=True):
    """Replace all readings in `rows` by random speeds, a quarter of them missing."""
    rng = np.random.default_rng(0)
    speed = d.speed.copy()
    new = rng.uniform(1, 70, speed[rows].shape) * (rng.random(speed[rows].shape) > 0.25)
    speed[rows] = new
    return replace(d, speed=speed, scaler=fit_scaler(speed, d.t_train) if refit_scaler else d.scaler)


def changed_rows(a, b):
    return np.flatnonzero((a != b).any(1))


def test_shapes_types_and_values(d, f):
    T, N = d.speed.shape
    for name in ("speed_scaled", "observed", "profile_eval", "profile_train", "speed_filled_eval", "speed_filled_train"):
        x = getattr(f, name)
        assert x.shape == (T, N) and x.dtype == np.float32 and np.isfinite(x).all(), name
    assert f.time_in_day.shape == (T,) and f.time_in_day.dtype == np.float32
    assert f.slot_in_day.dtype == f.day_of_week.dtype == np.int64
    assert 0 <= f.time_in_day.min() and f.time_in_day.max() < 1
    np.testing.assert_array_equal(np.rint(f.time_in_day * 288), f.slot_in_day)
    assert set(f.slot_in_day) == set(range(288)) and set(f.day_of_week) == set(range(7))
    assert f.day_of_week[0] == 3 and f.day_of_week[FIRST_MONDAY] == 0

    seen = d.speed != 0
    np.testing.assert_array_equal(f.observed, seen)
    np.testing.assert_array_equal(f.speed_scaled, d.scaler.transform(d.speed))
    for split, profile, filled in (("train", f.profile_train, f.speed_filled_train),
                                   ("val", f.profile_eval, f.speed_filled_eval),
                                   ("test", f.profile_eval, f.speed_filled_eval)):
        assert f.profile_for_split(split) is profile and f.filled_for_split(split) is filled
        assert 0 < profile.min() and profile.max() <= 70
        np.testing.assert_array_equal(filled[seen], f.speed_scaled[seen])
        np.testing.assert_array_equal(filled[~seen], d.scaler.transform(profile)[~seen])
    with pytest.raises(ValueError):
        f.profile_for_split("valid")


def test_profile_fallback():
    readings = np.zeros((3, SLOTS_PER_WEEK, 2), dtype=np.float32)
    readings[:, :, 0] = 60
    readings[:, 288:576, 0] = 0                 # sensor 0 never reports on Tuesday
    readings[:, 5 * 288:, 0] = 30               # and is slow at the weekend; sensor 1 never reports
    p = weekly_profile(readings)
    assert np.isfinite(p).all()
    assert abs(p[288 + 100, 0] - 60) < 2        # Tuesday falls back to the other weekdays
    assert abs(p[5 * 288 + 100, 0] - 30) < 2
    assert np.ptp(p[:, 1]) < 1e-9               # no data at all: network mean


def test_validation_and_test_readings_reach_nothing_used_in_training(d, f):
    first_unseen = d.t_train[-1] + 1            # first row that is not a training input
    d2 = perturb(d, slice(first_unseen, None))
    f2 = build_features(d2)
    assert d2.scaler == d.scaler
    np.testing.assert_array_equal(f2.profile_eval, f.profile_eval)
    np.testing.assert_array_equal(f2.profile_train, f.profile_train)
    for name in ("speed_scaled", "observed", "speed_filled_train", "speed_filled_eval"):
        np.testing.assert_array_equal(getattr(f2, name)[:first_unseen], getattr(f, name)[:first_unseen])


def test_a_training_week_never_reaches_its_own_profile(d, f):
    """Covers every training window: all rows whose windows can have a target in the week stay the same."""
    n_fit = d.t_train[-1] + 1
    starts = [0, *range(FIRST_MONDAY, n_fit, SLOTS_PER_WEEK)]
    assert len(starts) == 13
    for start, end in zip(starts, [*starts[1:], n_fit]):
        f2 = build_features(perturb(d, slice(start, end)))
        moved = changed_rows(f2.profile_train, f.profile_train)
        lo, hi = start - (SEQ_LEN + HORIZON - 1), end - 1 + (HORIZON - 1)
        assert len(moved) > 0 and not ((moved >= lo) & (moved <= hi)).any()
        # The test has teeth: the evaluation profile does change on the same rows.
        assert len(changed_rows(f2.profile_eval[start:end], f.profile_eval[start:end])) > 0


def sample_inputs(f, split, t):
    """Everything a model may read for the window anchored at t."""
    x, both = slice(t - SEQ_LEN + 1, t + 1), slice(t - SEQ_LEN + 1, t + HORIZON + 1)
    return [f.speed_scaled[x], f.observed[x], f.filled_for_split(split)[x], f.profile_for_split(split)[both],
            f.time_in_day[both], f.slot_in_day[both], f.day_of_week[both]]


def test_future_targets_do_not_reach_the_inputs_of_their_sample(d, f):
    """The scaler is held fixed: its two numbers summarise all training rows, as in the reference code."""
    midnight = FIRST_MONDAY + 5 * SLOTS_PER_WEEK          # targets in the next week, or across the boundary
    cases = [("train", t) for t in (11, 5000, midnight - 13, midnight - 12, midnight - 6, midnight - 1,
                                    midnight, midnight + 10, d.t_train[-1])]
    cases += [("val", d.t_val[0]), ("val", d.t_val[-1]), ("test", d.t_test[0]), ("test", d.t_test[-1])]
    for split, t in cases:
        f2 = build_features(perturb(d, slice(t + 1, t + HORIZON + 1), refit_scaler=False))
        for a, b in zip(sample_inputs(f, split, t), sample_inputs(f2, split, t)):
            np.testing.assert_array_equal(a, b, err_msg=f"{split} anchor {t}")


def test_build_is_deterministic(d, f):
    g = build_features(d)
    for name, x in vars(f).items():
        np.testing.assert_array_equal(x, getattr(g, name))
