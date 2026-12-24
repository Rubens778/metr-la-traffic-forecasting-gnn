"""Metrics against values computed by hand."""
import numpy as np
import pytest
import torch

from src.metrics import horizon_table, masked_mae_torch, masked_metrics

TRUE = np.array([50.0, 0.0, 20.0, 40.0])      # the second reading is missing
PRED = np.array([53.0, 99.0, 16.0, 40.0])     # errors 3, (ignored), -4, 0


def test_hand_computed_values_ignore_missing_targets():
    m = masked_metrics(PRED, TRUE)
    assert m["MAE"] == pytest.approx(7 / 3)
    assert m["RMSE"] == pytest.approx((25 / 3) ** 0.5)
    assert m["MAPE"] == pytest.approx((3 / 50 + 4 / 20 + 0) / 3 * 100)      # 8.667 %


def test_changing_a_masked_prediction_changes_nothing():
    other = PRED.copy()
    other[1] = -1000
    assert masked_metrics(other, TRUE) == masked_metrics(PRED, TRUE)


def test_torch_loss_equals_the_numpy_mae():
    loss = masked_mae_torch(torch.tensor(PRED), torch.tensor(TRUE))
    assert loss.item() == pytest.approx(7 / 3)


def test_horizon_table_uses_single_steps_and_a_pooled_mean():
    true = np.full((2, 3, 12), 10.0)
    pred = true + np.arange(1, 13)             # the error at step h is h mph
    table = horizon_table(pred, true)
    assert [table[k]["MAE"] for k in ("h3", "h6", "h12", "avg_1_12")] == pytest.approx([3, 6, 12, 6.5])
    assert table["h12"]["MAPE"] == pytest.approx(120)
    assert table["avg_1_12"]["RMSE"] == pytest.approx((650 / 12) ** 0.5)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", [0, 1])      # a scored entry and a masked entry
def test_non_finite_predictions_stop(bad, where):
    pred = PRED.copy()
    pred[where] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        masked_metrics(pred, TRUE)
    assert not torch.isfinite(masked_mae_torch(torch.tensor(pred), torch.tensor(TRUE)))      # train.py stops on this


def test_shape_mismatch_and_empty_targets_stop():
    with pytest.raises(ValueError, match="shape"):
        masked_metrics(np.ones((2, 1)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="missing"):
        masked_metrics(np.ones(3), np.zeros(3))


def test_an_all_missing_training_batch_gives_zero_loss():
    assert masked_mae_torch(torch.ones(4), torch.zeros(4)).item() == 0
