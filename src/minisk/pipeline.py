"""TV1 · A05. Pipeline học khi fit, dùng lại thống kê khi predict."""

from collections.abc import Sequence
from typing import Self

from minisk.base import Predictor, Transformer
from minisk.types import Array
from minisk.validation import check_X, check_X_y


class Pipeline:
    """Ghép các bước biến đổi có thứ tự với một mô hình dự đoán."""

    def __init__(self, steps: Sequence[Transformer], model: Predictor) -> None:
        self._steps = tuple(steps)
        self._model = model
        self._is_fitted = False

    @property
    def steps(self) -> tuple[Transformer, ...]:
        """Trả về các bước theo thứ tự xử lý."""
        return self._steps

    @property
    def model(self) -> Predictor:
        """Trả về mô hình cuối chuỗi."""
        return self._model

    def fit(self, X: Array, y: Array) -> Self:
        """Học từng bước trên X hiện tại, sau đó huấn luyện mô hình cuối."""
        self._is_fitted = False
        Xt, y = check_X_y(X, y)
        for step in self._steps:
            step.fit(Xt)
            Xt = step.transform(Xt)
        self._model.fit(Xt, y)
        self._is_fitted = True
        return self

    def predict(self, X: Array) -> Array:
        """Biến đổi X bằng các bước đã học rồi gọi mô hình cuối."""
        if not self._is_fitted:
            raise RuntimeError("Cần gọi fit() thành công trước khi dự đoán.")
        Xt = check_X(X)
        for step in self._steps:
            Xt = step.transform(Xt)
        return self._model.predict(Xt)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(steps={self._steps!r}, model={self._model!r})"
