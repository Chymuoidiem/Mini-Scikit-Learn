"""TV1 · A05. Dùng đối tượng giả để kiểm tra thứ tự fit, transform và predict."""

from typing import Self

import numpy as np
import pytest

from minisk.base import Predictor, Transformer
from minisk.pipeline import Pipeline
from minisk.types import Array


class FakeTransformer(Transformer):
    def __init__(
        self, calls: list[str], name: str, *, factor: float = 1.0, offset: float = 0.0
    ) -> None:
        self.calls = calls
        self.name = name
        self.factor = factor
        self.offset = offset
        self.fit_input: Array | None = None
        self.fail_fit = False

    def fit(self, X: Array) -> Self:
        self.calls.append(f"{self.name}.fit")
        if self.fail_fit:
            raise ValueError("Bước biến đổi không học được.")
        self.fit_input = X.copy()
        return self

    def transform(self, X: Array) -> Array:
        self.calls.append(f"{self.name}.transform")
        assert self.fit_input is not None
        return X * self.factor + self.offset


class FakePredictor:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.fit_input: tuple[Array, Array] | None = None
        self.fail_fit = False

    def fit(self, X: Array, y: Array) -> Self:
        self.calls.append("model.fit")
        if self.fail_fit:
            raise ValueError("Mô hình không học được.")
        self.fit_input = X.copy(), y.copy()
        return self

    def predict(self, X: Array) -> Array:
        self.calls.append("model.predict")
        assert self.fit_input is not None