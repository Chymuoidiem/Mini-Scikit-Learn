"""TV3 · C10. Kiểm tra có scikit-learn để đối chiếu và fixture phân loại bắt được rò rỉ."""

from importlib import import_module

import numpy as np
import pytest
from numpy.typing import NDArray

from minisk.data import Dataset, train_test_split
from minisk.preprocessing import StandardScaler
from minisk.types import Array


def test_reference_library_is_installed() -> None:
    # Không dùng importorskip, thiếu scikit-learn thì test phải trượt thay vì bị bỏ qua
    import_module("sklearn")


def test_row_ids_follow_their_rows_through_a_shuffled_split(
    classification_data: tuple[Array, Array, NDArray[np.intp]],
) -> None:
    X, _, row_ids = classification_data
    # Đặt ID vào chỗ của y khi chia để biết mỗi hàng về tập nào
    split = train_test_split(Dataset.from_arrays(X, row_ids), test_size=2, shuffle=True, seed=42)
    train_ids = split.train.y.astype(np.intp)
    test_ids = split.test.y.astype(np.intp)

    assert sorted([*train_ids, *test_ids]) == row_ids.tolist()
    np.testing.assert_array_equal(split.train.X, X[train_ids])
    np.testing.assert_array_equal(split.test.X, X[test_ids])


@pytest.mark.parametrize("held_out", range(4))
def test_scaler_mean_reveals_a_leaked_row(
    classification_data: tuple[Array, Array, NDArray[np.intp]], held_out: int
) -> None:
    X, _, row_ids = classification_data
    # Mỗi lượt tạo scaler mới và chỉ học các hàng còn lại, giống một fold của CV
    clean = StandardScaler().fit(X[row_ids != held_out])
    leaked = StandardScaler().fit(X)

    np.testing.assert_allclose(leaked.mean_, [4.0], rtol=0, atol=1e-8)
    assert abs(clean.mean_[0] - leaked.mean_[0]) > 0.3
