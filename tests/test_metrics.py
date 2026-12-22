"""TV3 · C02. Kiểm tra MSE bằng 0, bằng 0,5 và đầu vào không tương thích."""

import numpy as np
import pytest

from minisk.metrics import mean_squared_error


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
    assert isinstance(result, float)
