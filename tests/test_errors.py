"""TV2 · B10. Kiểm tra cây ngoại lệ MiniSKError, check_is_fitted và check_n_features."""

import numpy as np
import pytest
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError, MiniSKError, NotFittedError
from minisk.validation import check_is_fitted, check_n_features, check_X, check_X_y


def test_error_hierarchy_keeps_standard_base_types() -> None:
    assert issubclass(MiniSKError, Exception)
    assert issubclass(InvalidDataError, MiniSKError)
    assert issubclass(InvalidDataError, ValueError)
    assert issubclass(NotFittedError, MiniSKError)
    assert issubclass(NotFittedError, RuntimeError)


@pytest.mark.parametrize(
    ("bad_x", "keyword"),
    [
        ([1.0, 2.0, 3.0], "2D"),
        (np.empty((0, 2)), "rỗng"),
        ([[1.0, np.nan], [2.0, 3.0]], "NaN"),
        ([[1.0, np.inf], [2.0, 3.0]], "vô cực"),
        ([[True, False], [False, True]], "bool"),
        (np.array([[complex(1, float("nan"))]]), "số phức"),
        ([[10**400]], "float64"),
    ],
)
def test_check_x_raises_invalid_data_and_value_error(bad_x: ArrayLike, keyword: str) -> None:
    with pytest.raises(InvalidDataError, match=keyword) as exc_info:
        check_X(bad_x)
    assert isinstance(exc_info.value, MiniSKError)
    assert isinstance(exc_info.value, ValueError)


def test_check_x_y_raises_invalid_data_for_y_issues() -> None:
    X = np.array([[0.0, 7.0], [1.0, 7.0]])
    with pytest.raises(InvalidDataError, match="1D"):
        check_X_y(X, np.array([[1.0], [3.0]]))
    with pytest.raises(ValueError, match="không khớp"):
        check_X_y(X, [1.0])
    with pytest.raises(MiniSKError, match="NaN"):
        check_X_y(X, [1.0, np.nan])


def test_check_is_fitted() -> None:
    check_is_fitted(True)

    with pytest.raises(NotFittedError, match="fit") as exc_info:
        check_is_fitted(False)
    assert isinstance(exc_info.value, MiniSKError)
    assert isinstance(exc_info.value, RuntimeError)

    with pytest.raises(RuntimeError, match="fit"):
        check_is_fitted(False)


def test_check_n_features_valid_and_invalid_inputs() -> None:
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    check_n_features(X, 3)

    with pytest.raises(InvalidDataError, match="3 cột.*2 cột") as exc_info:
        check_n_features(X, 2)
    assert isinstance(exc_info.value, MiniSKError)
    assert isinstance(exc_info.value, ValueError)

    with pytest.raises(InvalidDataError, match="2D"):
        check_n_features(np.array([1.0, 2.0]), 2)


@pytest.mark.parametrize("bad_n", [0, -2, True])
def test_check_n_features_rejects_invalid_n(bad_n: int) -> None:
    X = np.array([[1.0, 2.0]])
    with pytest.raises(InvalidDataError):
        check_n_features(X, bad_n)


def test_check_x_wraps_ragged_array_with_original_cause() -> None:
    with pytest.raises(InvalidDataError, match="float64") as exc_info:
        check_X([[1.0, 2.0], [3.0]])
    assert isinstance(exc_info.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("bad_x", "keyword"),
    [
        ([[True, 2.0]], "bool"),
        ([[np.bool_(True), 2.0]], "bool"),
        ([[1.0, complex(1, 0)]], "số phức"),
        (np.array([[True, 2.0]], dtype=object), "bool"),
        (np.array([[1.0, complex(1, 2)]], dtype=object), "số phức"),
        (np.array([[np.complex128(1 + 2j), 2.0]], dtype=object), "số phức"),
        (np.array([[1.0, [False]]], dtype=object), "bool"),
    ],
)
def test_check_x_rejects_mixed_and_object_bool_or_complex(
    bad_x: ArrayLike,
    keyword: str,
) -> None:
    with pytest.raises(InvalidDataError, match=keyword):
        check_X(bad_x)


def test_check_x_y_rejects_mixed_bool_in_y() -> None:
    with pytest.raises(InvalidDataError, match="bool"):
        check_X_y([[1.0], [2.0]], [False, 1])
