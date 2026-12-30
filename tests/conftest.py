"""Fixture chung cho cả nhóm. Không cần tệp ngoài hoặc mạng để chạy test."""

import numpy as np
import pytest
from numpy.typing import NDArray

from minisk.types import Array


@pytest.fixture
def regression_data() -> tuple[Array, Array]:
    """Tạo 4 mẫu huấn luyện và 2 mẫu kiểm tra theo thứ tự."""
    x = np.arange(6, dtype=np.float64)
    features = np.column_stack((x, np.full_like(x, 7)))
    targets = 2 * x + 1
    return features, targets


@pytest.fixture
def classification_data() -> tuple[Array, Array, NDArray[np.intp]]:
    """Tạo 4 mẫu thuộc hai lớp 2 và 8, trả X, y và ID hàng tách riêng khỏi X.

    Nhãn không phải 0 và 1 để lộ lỗi lấy vị trí argmax làm nhãn.
    Trung bình x bằng 4, bỏ bất kỳ hàng nào ra cũng khác 4 để lộ lỗi học cả hàng kiểm tra.
    """
    features = np.array([[0.0], [2.0], [5.0], [9.0]])
    labels = np.array([2.0, 2.0, 8.0, 8.0])
    row_ids = np.arange(4, dtype=np.intp)
    return features, labels, row_ids
