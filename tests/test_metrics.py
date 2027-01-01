"""TV3 · C02, C13, C14. Kiểm tra MSE, neg_mse, accuracy, precision và recall macro."""

from collections.abc import Callable

import numpy as np
import pytest

from minisk.errors import InvalidDataError
from minisk.metrics import (
    accuracy_score,
    mean_squared_error,
    neg_mse,
    precision_score,
    recall_score,
)
from minisk.types import Array

type Metric = Callable[[Array, Array], float]

CLASSIFICATION_METRICS = [accuracy_score, precision_score, recall_score]


def test_mse_0() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert mean_squared_error(y_true, y_pred) == 0.0


def test_mse_half() -> None:
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([1.0, 1.0])
    assert mean_squared_error(y_true, y_pred) == pytest.approx(0.5)


def test_mse_rejects_column_vector() -> None:
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="shape"):
        mean_squared_error(y, y.reshape(-1, 1))


def test_mse_rejects_2d_arrays() -> None:
    y = np.array([[1.0], [2.0], [3.0]])
    with pytest.raises(ValueError, match="1D"):
        mean_squared_error(y, y.copy())


def test_mse_rejects_empty_arrays() -> None:
    with pytest.raises(ValueError, match="rỗng"):
        mean_squared_error(np.array([]), np.array([]))


def test_mse_rejects_nan() -> None:
    with pytest.raises(ValueError, match="hữu hạn"):
        mean_squared_error(np.array([1.0, 2.0]), np.array([1.0, np.nan]))


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_mse_rejects_inf(bad: float) -> None:
    with pytest.raises(ValueError, match="hữu hạn"):
        mean_squared_error(np.array([1.0, 2.0]), np.array([1.0, bad]))


def test_mse_rejects_different_lengths() -> None:
    with pytest.raises(ValueError, match="shape"):
        mean_squared_error(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))


@pytest.mark.parametrize("bad", [[True], ["1"], [1 + 2j]])
def test_mse_rejects_non_real_dtype(bad: list[object]) -> None:
    with pytest.raises(ValueError, match="số thực"):
        mean_squared_error(np.array(bad), np.array([1.0]))


def test_mse_returns_python_float() -> None:
    result = mean_squared_error(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
    # np.float64 kế thừa float nên isinstance không phát hiện được
    assert type(result) is float


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ([1e154, 1e154], 1e308),  # Tổng bình phương 2e308 vượt float64, trung bình thì không
        ([2e154, 0.0, 0.0, 0.0], 1e308),  # Riêng bình phương 4e308 đã vượt float64
        ([1e-154, 1e-154], 1e-308),
    ],
)
def test_mse_keeps_precision_at_extreme_scale(errors: list[float], expected: float) -> None:
    y_true = np.array(errors)
    y_pred = np.zeros(len(errors))
    assert mean_squared_error(y_true, y_pred) == pytest.approx(expected, rel=1e-12, abs=0)
    assert neg_mse(y_true, y_pred) == pytest.approx(-expected, rel=1e-12, abs=0)


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("metric", [mean_squared_error, neg_mse])
@pytest.mark.parametrize(
    ("y_true", "y_pred"), [([1e200, 0.0], [0.0, 0.0]), ([1e308, 0.0], [-1e308, 0.0])]
)
def test_mse_rejects_result_beyond_float64(
    metric: Metric, y_true: list[float], y_pred: list[float]
) -> None:
    with pytest.raises(InvalidDataError, match="vượt giới hạn"):
        metric(np.array(y_true), np.array(y_pred))


def test_neg_mse_matches_hand_calculation() -> None:
    # Bình phương sai số là 1 và 4, trung bình 2.5
    result = neg_mse(np.array([1.0, 3.0]), np.array([2.0, 1.0]))
    assert result == pytest.approx(-2.5)
    assert type(result) is float


def test_neg_mse_is_larger_for_better_predictions() -> None:
    y_true = np.array([1.0, 3.0])
    assert neg_mse(y_true, np.array([1.0, 2.0])) > neg_mse(y_true, np.array([2.0, 1.0]))


def test_classification_metrics_match_hand_calculation() -> None:
    # Precision từng lớp là 1, 1/2, 1. Recall từng lớp là 1/2, 1, 1/2
    y_true = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    y_pred = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)
    assert precision_score(y_true, y_pred) == pytest.approx(5 / 6)
    assert recall_score(y_true, y_pred) == pytest.approx(2 / 3)


def test_class_without_predictions_has_zero_precision() -> None:
    # Lớp 8 không được đoán lần nào. Precision là 3/4 và 0/0, recall là 3/3 và 0/1
    y_true = np.array([2.0, 2.0, 2.0, 8.0])
    y_pred = np.array([2.0, 2.0, 2.0, 2.0])
    assert accuracy_score(y_true, y_pred) == pytest.approx(3 / 4)
    assert precision_score(y_true, y_pred) == pytest.approx(3 / 8)
    assert recall_score(y_true, y_pred) == pytest.approx(1 / 2)


def test_class_only_in_predictions_still_counts() -> None:
    # Lớp 5 không có mẫu thật. Precision là 1/1, 0/1, 0/1, recall là 1/2, 0/0, 0/1
    y_true = np.array([2.0, 2.0, 8.0])
    y_pred = np.array([2.0, 8.0, 5.0])
    assert accuracy_score(y_true, y_pred) == pytest.approx(1 / 3)
    assert precision_score(y_true, y_pred) == pytest.approx(1 / 3)
    assert recall_score(y_true, y_pred) == pytest.approx(1 / 6)


@pytest.mark.parametrize("metric", CLASSIFICATION_METRICS)
def test_classification_metrics_reach_both_ends(metric: Metric) -> None:
    y_true = np.array([2.0, 8.0, 8.0])
    assert metric(y_true, y_true) == 1.0
    assert metric(y_true, np.array([8.0, 2.0, 2.0])) == 0.0


@pytest.mark.parametrize("metric", CLASSIFICATION_METRICS)
def test_classification_metrics_return_python_float(metric: Metric) -> None:
    assert type(metric(np.array([2.0, 8.0]), np.array([2.0, 2.0]))) is float


@pytest.mark.parametrize("metric", CLASSIFICATION_METRICS)
@pytest.mark.parametrize(
    ("y_true", "y_pred", "message"),
    [
        ([], [], "rỗng"),
        ([[2.0], [8.0]], [[2.0], [8.0]], "1D"),
        ([2.0, 8.0], [[2.0], [8.0]], "shape"),
        ([2.0, 8.0, 8.0], [2.0, 8.0], "shape"),
        ([2.0, np.nan], [2.0, 8.0], "hữu hạn"),
        ([2.0, 8.0], [2.0, np.nan], "hữu hạn"),
        ([2.0, 8.0], [2.0, np.inf], "hữu hạn"),
        ([2.0, 8.0], [2.0, -np.inf], "hữu hạn"),
        (["2", "8"], [2.0, 8.0], "số thực"),
        ([True, False], [2.0, 8.0], "số thực"),
        ([2.0, 8.0], [2 + 1j, 8.0], "số thực"),
    ],
)
def test_classification_metrics_reject_invalid_input(
    metric: Metric, y_true: list[object], y_pred: list[object], message: str
) -> None:
    with pytest.raises(InvalidDataError, match=message):
        metric(np.array(y_true), np.array(y_pred))


@pytest.mark.parametrize("metric", [*CLASSIFICATION_METRICS, mean_squared_error, neg_mse])
@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [([True, 2.0], [False, 8]), ([True, 2.0], [1.0, 8.0]), ([1.0, 8.0], [False, 8])],
)
def test_metrics_reject_bool_mixed_in_list(
    metric: Callable[[object, object], float], y_true: list[object], y_pred: list[object]
) -> None:
    # Truyền thẳng list vì np.array sẽ đổi True thành 1.0 trước khi hàm kịp kiểm tra
    with pytest.raises(InvalidDataError, match="bool"):
        metric(y_true, y_pred)


def test_mse_raises_library_error() -> None:
    with pytest.raises(InvalidDataError, match="shape"):
        mean_squared_error(np.array([1.0, 2.0]), np.array([1.0]))
