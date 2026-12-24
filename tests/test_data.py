"""The data protocol: split, scaler, windows, checksums. Reads the real data files in data/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import HORIZON, SEQ_LEN, fit_scaler, load_metr_la, purged_anchors, verify_checksums  # noqa: E402


@pytest.fixture(scope="module")
def d():
    return load_metr_la()


def input_rows(t):
    return np.asarray(t)[:, None] + np.arange(-SEQ_LEN + 1, 1)


def target_rows(t):
    return np.asarray(t)[:, None] + np.arange(1, HORIZON + 1)


def test_file_contents(d):
    assert d.speed.shape == (34272, 207) and d.adj.shape == (207, 207)
    assert d.index[0] == pd.Timestamp("2012-03-01 00:00") and d.index[-1] == pd.Timestamp("2012-06-27 23:55")
    assert (np.diff(d.index.values) == np.timedelta64(5, "m")).all()
    assert d.speed.min() == 0 and d.speed.max() == 70
    assert (d.speed == 0).mean() == pytest.approx(0.0811, abs=5e-5)


def test_split_counts_and_dates(d):
    assert (len(d.t_train), len(d.t_val), len(d.t_test)) == (23974, 3425, 6850)
    assert np.array_equal(np.concatenate([d.t_train, d.t_val, d.t_test]), np.arange(11, 34260))
    dates = [(d.index[t[0] - 11], d.index[t[0] + 1], d.index[t[-1] + 12]) for t in (d.t_train, d.t_val, d.t_test)]
    expected = [("2012-03-01 00:00", "2012-03-01 01:00", "2012-05-23 07:40"),
                ("2012-05-23 05:50", "2012-05-23 06:50", "2012-06-04 05:05"),
                ("2012-06-04 03:15", "2012-06-04 04:15", "2012-06-27 23:55")]
    assert dates == [tuple(pd.Timestamp(x) for x in row) for row in expected]


def test_scaler_uses_training_inputs_only(d):
    assert d.scaler.mean == pytest.approx(54.4059, abs=5e-5)
    assert d.scaler.std == pytest.approx(19.4937, abs=5e-5)
    # Direct computation over the training input windows, one input step at a time.
    steps = [d.speed[d.t_train + k].astype(np.float64) for k in range(-SEQ_LEN + 1, 1)]
    mean = np.mean([s.mean() for s in steps])
    std = np.sqrt(np.mean([((s - mean) ** 2).mean() for s in steps]))
    assert d.scaler.mean == pytest.approx(mean, rel=1e-10)
    assert d.scaler.std == pytest.approx(std, rel=1e-10)
    # Any change after the last training input leaves it exactly the same.
    # (Both sides use a copy: the loaded array is column-major, which alters the last digit of a sum.)
    changed = d.speed.copy()
    changed[d.t_train[-1] + 1:] = 1.0
    assert fit_scaler(changed, d.t_train) == fit_scaler(d.speed.copy(), d.t_train)


def dcrnn_windows(speed, index):
    """Independent re-implementation of DCRNN's generate_training_data.py (time of day, no day of week)."""
    time_ind = (index.values - index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
    data = np.stack([speed, np.tile(time_ind[:, None], (1, speed.shape[1]))], axis=-1)
    x_offsets, y_offsets = np.arange(-11, 1), np.arange(1, 13)
    x, y = [], []
    for t in range(11, len(data) - 12):
        x.append(data[t + x_offsets])
        y.append(data[t + y_offsets])
    x, y = np.stack(x), np.stack(y)
    n_test, n_train = round(len(x) * 0.2), round(len(x) * 0.7)
    n_val = len(x) - n_test - n_train
    return {"train": (x[:n_train], y[:n_train]),
            "val": (x[n_train:n_train + n_val], y[n_train:n_train + n_val]),
            "test": (x[-n_test:], y[-n_test:])}


def test_windows_equal_dcrnn_script(d):
    sensors = [0, 103, 206]
    reference = dcrnn_windows(d.speed[:, sensors], d.index)
    for split, t in (("train", d.t_train), ("val", d.t_val), ("test", d.t_test)):
        x, y = reference[split]
        np.testing.assert_array_equal(x[..., 0], d.speed[input_rows(t)][..., sensors])
        np.testing.assert_array_equal(x[..., 0, 1].astype(np.float32), d.time_in_day[input_rows(t)])
        np.testing.assert_array_equal(y[..., 0], d.speed[target_rows(t)][..., sensors])


def test_no_target_step_inside_the_inputs(d):
    for t in (d.t_train, d.t_val, d.t_test):
        assert (input_rows(t).max(1) < target_rows(t).min(1)).all()


def test_purged_anchors_share_no_row_with_the_previous_split(d):
    def rows_used(t):
        return np.union1d(input_rows(t), target_rows(t))

    assert len(np.intersect1d(target_rows(d.t_test), target_rows(d.t_val))) == 11    # standard protocol
    for current, previous in ((d.t_test, d.t_val), (d.t_val, d.t_train)):
        kept = purged_anchors(current, previous)
        assert len(current) - len(kept) == 23
        assert len(np.intersect1d(rows_used(kept), rows_used(previous))) == 0
        # Not stricter than needed: the last dropped anchor does overlap.
        assert len(np.intersect1d(rows_used(current[22:23]), rows_used(previous))) == 1


def test_checksum_errors_are_clear(tmp_path):
    verify_checksums()
    with pytest.raises(FileNotFoundError, match="METR-LA.h5"):
        load_metr_la(tmp_path)
    (tmp_path / "METR-LA.h5").write_bytes(b"not the data")
    with pytest.raises(ValueError, match="expected SHA-256"):
        load_metr_la(tmp_path)
