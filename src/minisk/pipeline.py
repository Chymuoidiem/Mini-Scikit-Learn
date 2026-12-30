"""TV1 · A05, A13. Pipeline học khi fit, dùng lại thống kê khi predict."""

from collections.abc import Sequence
from typing import Self

from minisk.base import Predictor, Transformer
from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_is_fitted, check_X, check_X_y


def _checked_steps(steps: Sequence[Transformer]) -> tuple[Transformer, ...]:
    if isinstance(steps, (str, bytes, bytearray)) or not isinstance(steps, Sequence):
        raise InvalidDataError("steps phải là một dãy Transformer.")

    result = tuple(steps)

    if not all(isinstance(step, Transformer) for step in result):
        raise InvalidDataError("Mỗi phần tử của steps phải là Transformer.")

    return result


class Pipeline:
    """Ghép các bước biến đổi có thứ tự với một mô hình dự đoán."""

    def __init__(self, steps: Sequence[Transformer], model: Predictor) -> None:
        self._steps = _checked_steps(steps)
        self._check_model(model)
        self._model = model
        self._is_fitted = False

    def _check_model(self, model: Predictor) -> None:
        """Kiểm tra giao diện và phát hiện vòng tham chiếu giữa các Pipeline."""
        if isinstance(model, type) or not all(
            callable(getattr(model, name, None)) for name in ("fit", "predict")
        ):
            raise InvalidDataError("model phải có phương thức fit và predict.")

        seen = {id(self)}
        while isinstance(model, Pipeline):
            if id(model) in seen:
                raise InvalidDataError("Các Pipeline không được tạo vòng tham chiếu.")
            seen.add(id(model))
            model = model.model

    @property
    def steps(self) -> tuple[Transformer, ...]:
        """Trả về các bước theo thứ tự xử lý."""
        return self._steps

    @property
    def model(self) -> Predictor:
        """Trả về mô hình cuối chuỗi."""
        return self._model

    def get_params(self) -> dict[str, object]:
        """Trả về dict mới, giữ nguyên các đối tượng trong cấu hình."""
        return {"steps": self._steps, "model": self._model}

    def set_params(
        self, *, steps: Sequence[Transformer] | None = None, model: Predictor | None = None
    ) -> Self:
        """None giữ nguyên thành phần tương ứng, steps=() xóa mọi bước."""
        new_steps = self._steps if steps is None else _checked_steps(steps)
        new_model = self._model if model is None else model
        self._check_model(new_model)

        same_steps = len(new_steps) == len(self._steps) and all(
            a is b for a, b in zip(new_steps, self._steps, strict=True)
        )

        if not same_steps or new_model is not self._model:
            self._steps = new_steps
            self._model = new_model
            self._is_fitted = False

        return self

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
        check_is_fitted(self._is_fitted)
        Xt = check_X(X)
        for step in self._steps:
            Xt = step.transform(Xt)
        return self._model.predict(Xt)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(steps={self._steps!r}, model={self._model!r})"
