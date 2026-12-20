"""Fixture chung cho cả nhóm. Không cần tệp ngoài hoặc mạng để chạy test."""

import numpy as np
import pytest

from minisk.types import Array


@pytest.fixture
def regression_data() -> tuple[Array, Array]:
    """Tạo 4 mẫu huấn luyện và 2 mẫu kiểm tra theo thứ tự."""
    x = np.arange(6, dtype=np.float64)
    features = np.column_stack((x, np.full_like(x, 7)))
    targets = 2 * x + 1
    return features, targets
