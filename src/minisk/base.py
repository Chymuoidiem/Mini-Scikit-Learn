"""TV1 · A02, A03. Giao diện cơ sở cho mô hình và bộ biến đổi.

X là ma trận có dạng (n_samples, n_features). y và kết quả dự đoán
là vectơ có dạng (n_samples,). Các mảng dùng kiểu float64.
"""

from abc import ABC, abstractmethod
from typing import Protocol, Self

from minisk.types import Array


class Estimator(ABC):
    """Lớp trừu tượng cho mô hình học có giám sát."""

    @abstractmethod
    def fit(self, X: Array, y: Array) -> Self:
        """Huấn luyện trên đặc trưng X và đích y rồi trả về self."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: Array) -> Array:
        """Dùng mô hình đã huấn luyện để dự đoán một giá trị cho mỗi hàng của X."""
        raise NotImplementedError


class Regressor(Estimator):
    """Lớp trừu tượng cho mô hình dự đoán giá trị liên tục."""


class Transformer(ABC):
    """Lớp trừu tượng cho bộ biến đổi đặc trưng học từ X."""

    @abstractmethod
    def fit(self, X: Array) -> Self:
        """Học cấu hình biến đổi từ tập huấn luyện X rồi trả về self."""
        ...

    @abstractmethod
    def transform(self, X: Array) -> Array:
        """Biến đổi X bằng cấu hình đã học và giữ nguyên số mẫu."""
        ...


class Predictor(Protocol):
    """Giao diện fit và predict mà mô hình cuối của Pipeline cần đáp ứng."""

    def fit(self, X: Array, y: Array) -> Self:
        """Huấn luyện trên đặc trưng X và đích y rồi trả về self."""
        ...

    def predict(self, X: Array) -> Array:
        """Dùng mô hình đã huấn luyện để dự đoán một giá trị cho mỗi hàng của X."""
        ...
