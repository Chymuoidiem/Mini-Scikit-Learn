"""TV2 · B12. Kiểm tra MinMaxScaler, LabelEncoder và ReprMixin."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError, NotFittedError
from minisk.mixins import ReprMixin
from minisk.preprocessing import LabelEncoder, MinMaxScaler


def test_minmax_scaler_matches_hand_calculation_and_constant_column() -> None:
    X_train = np.array([[1.0, 7.0], [3.0, 7.0]])
    X_test = np.array([[5.0, 7.0]])
    scaler = MinMaxScaler()

    fitted = scaler.fit(X_train)
    assert fitted is scaler
    np.testing.assert_allclose(scaler.data_min_, [1.0, 7.0])
    np.testing.assert_allclose(scaler.range_, [2.0, 1.0])
    assert scaler.n_features_in_ == 2

    train_scaled = scaler.transform(X_train)
    test_scaled = scaler.transform(X_test)
    below_min_scaled = scaler.transform(np.array([[-1.0, 7.0]]))
    np.testing.assert_allclose(train_scaled, [[0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(test_scaled, [[2.0, 0.0]])
    np.testing.assert_allclose(below_min_scaled, [[-1.0, 0.0]])
    # Không cập nhật min/range khi biến đổi tập kiểm tra
    np.testing.assert_allclose(scaler.data_min_, [1.0, 7.0])
    np.testing.assert_allclose(scaler.range_, [2.0, 1.0])


def test_minmax_scaler_handles_float_constant_column() -> None:
    X = np.array([[0.1], [0.1], [0.1]])
    scaler = MinMaxScaler().fit(X)

    np.testing.assert_array_equal(scaler.data_min_, [0.1])
    np.testing.assert_array_equal(scaler.range_, [1.0])
    np.testing.assert_array_equal(scaler.transform(X), np.zeros((3, 1)))


def test_minmax_scaler_keeps_input_unchanged_and_refit_overwrites() -> None:
    X = np.array([[1.0, 10.0], [5.0, 20.0]])
    original = X.copy()
    scaler = MinMaxScaler().fit(X)
    transformed = scaler.transform(X)
    transformed[0, 0] = -99.0
    np.testing.assert_array_equal(X, original)

    scaler.fit([[10.0, 0.0], [20.0, 4.0]])
    np.testing.assert_allclose(scaler.data_min_, [10.0, 0.0])
    np.testing.assert_allclose(scaler.range_, [10.0, 4.0])


def test_minmax_scaler_validation_errors() -> None:
    scaler = MinMaxScaler()
    with pytest.raises(NotFittedError, match="fit"):
        scaler.transform([[1.0, 2.0]])

    scaler.fit([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(InvalidDataError, match="3 cột.*2 cột"):
        scaler.transform([[1.0, 2.0, 3.0]])
    with pytest.raises(InvalidDataError, match="2D"):
        scaler.transform([1.0, 2.0])
    with pytest.raises(InvalidDataError, match="NaN"):
        scaler.transform([[np.nan, 2.0]])


def test_label_encoder_roundtrip_sorted_classes() -> None:
    encoder = LabelEncoder()
    fitted = encoder.fit(["b", "a", "b"])
    assert fitted is encoder
    np.testing.assert_array_equal(encoder.classes_, np.array(["a", "b"]))

    codes = encoder.transform(["b", "a", "b"])
    assert codes.dtype == np.float64
    np.testing.assert_array_equal(codes, [1.0, 0.0, 1.0])
    assert encoder.inverse_transform(codes) == ["b", "a", "b"]
    encoder.transform(["b"])
    np.testing.assert_array_equal(encoder.classes_, ["a", "b"])


def test_label_encoder_refit_overwrites_previous_classes() -> None:
    encoder = LabelEncoder().fit(["b", "a"])
    encoder.fit(["z", "m", "m"])
    np.testing.assert_array_equal(encoder.classes_, np.array(["m", "z"]))
    np.testing.assert_array_equal(encoder.transform(["z", "m"]), [1.0, 0.0])


def test_label_encoder_rejects_unfitted_and_unknown_label() -> None:
    encoder = LabelEncoder()
    with pytest.raises(NotFittedError, match="fit"):
        encoder.transform(["a"])
    with pytest.raises(NotFittedError, match="fit"):
        encoder.inverse_transform([0])

    encoder.fit(["b", "a", "b"])
    with pytest.raises(InvalidDataError, match="Nhãn lạ"):
        encoder.transform(["c"])


@pytest.mark.parametrize(
    "bad_labels",
    [
        "ab",
        [],
        ["a", "   "],
        ["a", 1],
    ],
)
def test_label_encoder_rejects_invalid_labels(bad_labels: object) -> None:
    encoder = LabelEncoder()
    with pytest.raises(InvalidDataError):
        encoder.fit(bad_labels)  # type: ignore[arg-type]

    fitted = LabelEncoder().fit(["b", "a", "b"])
    with pytest.raises(InvalidDataError):
        fitted.transform(bad_labels)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_codes",
    [
        [-1],
        [1.5],
        [2],
        [],
        [[0, 1]],
        [True],
        [True, 0.0],
        [1, False],
        [np.bool_(True), 0.0],
        (True, 0),
        np.array([True, False]),
        np.array([complex(1, 0), complex(0, 0)]),
        np.array([True, 0], dtype=object),
        np.array([complex(1, 0), 0], dtype=object),
        [np.nan],
        [np.inf],
        [complex(1, 0)],
        ["a"],
        ["1"],
        [b"1"],
        np.array(["1"]),
        np.array([1.0, 1.5]),
        np.array([np.nan]),
        [1.0 + 1e-15],
        [np.float32(1.5)],
        [Decimal("0.5")],
        [Decimal("1.0000000000000000001")],
        [Fraction(3, 2)],
        [Fraction(10**20 + 1, 10**20)],
        np.array([Decimal("1.0000000000000000001")], dtype=object),
        np.array(["2026-01-01"], dtype="datetime64[D]"),
    ],
)
def test_label_encoder_rejects_invalid_codes(bad_codes: ArrayLike) -> None:
    encoder = LabelEncoder().fit(["b", "a", "b"])
    with pytest.raises(InvalidDataError):
        encoder.inverse_transform(bad_codes)


def test_label_encoder_rejects_ragged_codes_preserving_cause() -> None:
    encoder = LabelEncoder().fit(["b", "a", "b"])
    with pytest.raises(InvalidDataError) as exc_info:
        encoder.inverse_transform([[0, 1], [0]])  # type: ignore[arg-type]
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_minmax_scaler_and_label_encoder_use_repr_mixin() -> None:
    scaler = MinMaxScaler()
    encoder = LabelEncoder()

    assert repr(scaler) == "MinMaxScaler()"
    assert repr(encoder) == "LabelEncoder()"
    assert MinMaxScaler.__repr__ is ReprMixin.__repr__
    assert LabelEncoder.__repr__ is ReprMixin.__repr__

    scaler.fit([[1.0, 7.0], [3.0, 7.0]])
    encoder.fit(["b", "a", "b"])
    assert repr(scaler) == "MinMaxScaler()"
    assert repr(encoder) == "LabelEncoder()"
