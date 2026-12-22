"""TV2 · B02. Thử mảng rỗng, sai chiều, khác số mẫu, NaN và vô cực."""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from minisk.types import Array
from minisk.validation import check_X, check_X_y


def test_check_x_y_accepts_valid_inputs(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    X_checked, y_checked = check_X_y(X, y)

    assert X_checked.dtype == np.float64
    assert y_checked.dtype == np.float64
    assert X_checked.shape == (6, 2)
    assert y_checked.shape == (6,)


def test_check_x_y_converts_lists_to_float64() -> None:
    X_checked, y_checked = check_X_y([[0, 7], [1, 7]], [1, 3])

    assert X_checked.dtype == np.float64
    assert y_checked.dtype == np.float64
    np.testing.assert_array_equal(X_checked, np.array([[0.0, 7.0], [1.0, 7.0]]))
    np.testing.assert_array_equal(y_checked, np.array([1.0, 3.0]))


@pytest.mark.parametrize(
    "bad_x",
    [
        1.0,
        [1.0, 2.0, 3.0],
        np.zeros((2, 2, 1)),
        [],
        [[]],
        np.empty((0, 2)),
        np.empty((3, 0)),
        [[1.0, np.nan], [2.0, 3.0]],
        [[1.0, np.inf], [2.0, 3.0]],
        [[1.0, -np.inf], [2.0, 3.0]],
        [[True, False], [False, True]],
        np.array([[complex(1, float("nan"))]]),
        [[10**400]],
    ],
)
def test_check_x_rejects_invalid_array(bad_x: ArrayLike) -> None:
    with pytest.raises(ValueError):
        check_X(bad_x)


def test_check_x_y_rejects_complex_arrays() -> None:
    with pytest.raises(ValueError, match="số phức"):
        check_X_y(np.array([[complex(1, float("nan"))]]), np.array([1.0]))
    with pytest.raises(ValueError, match="số phức"):
        check_X_y(np.array([[1.0, 2.0]]), np.array([complex(1, float("inf"))]))


def test_check_x_y_rejects_column_vector_y(regression_data: tuple[Array, Array]) -> None:
    X, y = regression_data
    with pytest.raises(ValueError, match="1D"):
        check_X_y(X, y.reshape(-1, 1))


@pytest.mark.parametrize(
    "bad_y",
    [
        [],
        [1.0, 3.0, 5.0],
        [1.0, 3.0, 5.0, 7.0, 9.0, np.nan],
        [1.0, 3.0, 5.0, 7.0, 9.0, -np.inf],
    ],
)
def test_check_x_y_rejects_invalid_y(
    regression_data: tuple[Array, Array],
    bad_y: ArrayLike,
) -> None:
    X, _ = regression_data
    with pytest.raises(ValueError):
        check_X_y(X, bad_y)
