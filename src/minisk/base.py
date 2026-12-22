"""TV1 · A02, A03. Giao diện cơ sở cho mô hình và bộ biến đổi.

X là ma trận có dạng (n_samples, n_features). y và kết quả dự đoán
là vectơ có dạng (n_samples,). Các mảng dùng kiểu float64.
"""

from abc import ABC, abstractmethod
from typing import Protocol, Self

from minisk.metrics import mean_squared_error
from minisk.types import Array


class Estimator(ABC):
    """Lớp trừu tượng cho mô hình học có giám sát."""

    def __init__(self, **params: object) -> None:
        self._params: dict[str, object] = params
        self._is_fitted = False

    def get_params(self) -> dict[str, object]:
        """Trả về bản sao cấu hình hiện tại của mô hình."""
        return self._params.copy()

    def _validate_param(self, key: str, value: object) -> None:
        """Cho phép lớp con kiểm tra giá trị trước khi cập nhật cấu hình."""
        return None

    def set_params(self, **params: object) -> Self:
        """Cập nhật tham số và yêu cầu fit lại nếu cấu hình thay đổi."""
        for key in params:
            if key not in self._params:
                raise ValueError(f"Có khóa lạ: {key}")

        for key, value in params.items():
            self._validate_param(key, value)

        if any(self._params[key] != value for key, value in params.items()):
            self._params.update(params)
            self._is_fitted = False

        return self

    def __repr__(self) -> str:
        """Hiển thị tên lớp và cấu hình hiện tại của mô hình."""
        params = ", ".join(f"{key}={value!r}" for key, value in self._params.items())
        return f"{type(self).__name__}({params})"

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

    def score_mse(self, X: Array, y: Array) -> float:
        """Trả về sai số bình phương trung bình của dự đoán trên X."""
        return mean_squared_error(y, self.predict(X))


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
