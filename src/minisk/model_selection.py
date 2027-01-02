"""TV2 · B15, TV1 · A16. Chia KFold và đánh giá chéo bằng chiến lược CVTask."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np

from minisk.base import Predictor
from minisk.errors import InvalidDataError
from minisk.types import Array, Indices, Params
from minisk.validation import check_X, check_X_y


@dataclass(frozen=True)
class KFold:
    """Sinh các cặp chỉ số (train, validation) cho đánh giá chéo k fold."""

    n_splits: int = 5
    shuffle: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.n_splits, bool) or not isinstance(self.n_splits, int):
            raise InvalidDataError(f"n_splits phải là số nguyên >= 2, nhận {self.n_splits!r}")
        if self.n_splits < 2:
            raise InvalidDataError(f"n_splits phải lớn hơn hoặc bằng 2, nhận {self.n_splits}")
        if not isinstance(self.shuffle, bool):
            raise InvalidDataError(f"shuffle phải là bool, nhận {self.shuffle!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise InvalidDataError(f"seed phải là số nguyên không âm, nhận {self.seed!r}")

    def _iter_folds(self, n_samples: int) -> Iterator[tuple[Indices, Indices]]:
        if self.shuffle:
            # Khởi tạo RNG cục bộ ngay trong split để gọi lại luôn tái lập cùng chỉ số
            rng = np.random.default_rng(self.seed)
            order: Indices = rng.permutation(n_samples).astype(np.intp)
        else:
            order = np.arange(n_samples, dtype=np.intp)

        base_size, remainder = divmod(n_samples, self.n_splits)
        fold_sizes = [base_size + (1 if fold < remainder else 0) for fold in range(self.n_splits)]

        start = 0
        for size in fold_sizes:
            stop = start + size
            # Sao chép riêng từng mảng để việc sửa chỉ số ngoài không ảnh hưởng fold sau
            val_idx: Indices = order[start:stop].copy()
            train_idx: Indices = np.concatenate((order[:start], order[stop:])).astype(np.intp)
            yield train_idx, val_idx
            start = stop

    def split(self, n_samples: int) -> Iterator[tuple[Indices, Indices]]:
        """Kiểm n_samples ngay lập tức rồi trả generator sinh từng cặp (train, validation)."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
            raise InvalidDataError(f"n_samples phải là số nguyên dương, nhận {n_samples!r}")
        if self.n_splits > n_samples:
            raise InvalidDataError(
                f"n_splits={self.n_splits} lớn hơn n_samples={n_samples}"
            )
        return self._iter_folds(n_samples)


class CVTask(Protocol):
    """Chiến lược học và chấm điểm dùng chung cho CV và tìm tham số."""

    def train(
        self, params: Params, X: Array, y: Array | None
    ) -> Predictor:
        ...

    def score(
        self, model: Predictor, X: Array, y: Array | None
    ) -> float:
        ...


@dataclass(frozen=True)
class SupervisedTask:
    """Đánh giá mô hình có giám sát."""

    build: Callable[[Params], Predictor]
    metric: Callable[[Array, Array], float]

    def train(
        self, params: Params, X: Array, y: Array | None
    ) -> Predictor:
        if y is None:
            raise InvalidDataError(
                "Cần y để huấn luyện có giám sát."
            )

        model = self.build(params)
        return model.fit(X, y)

    def score(
        self, model: Predictor, X: Array, y: Array | None
    ) -> float:
        if y is None:
            raise InvalidDataError(
                "Cần y để chấm điểm có giám sát."
            )

        return self.metric(y, model.predict(X))


def cross_val_score(
    task: CVTask,
    params: Params,
    X: Array,
    y: Array | None,
    cv: KFold
) -> tuple[float, ...]:
    if y is None:
        X = check_X(X)
    else:
        X, y = check_X_y(X, y)

    scores: list[float] = []

    for fold, (train, val) in enumerate(
        cv.split(len(X)), start=1
    ):
        y_train = None if y is None else y[train]
        y_val = None if y is None else y[val]

        try:
            model = task.train(
                params.copy(), X[train], y_train
            )

            score = float(
                task.score(model, X[val], y_val)
            )

            if not isfinite(score):
                raise InvalidDataError(
                    "Điểm phải hữu hạn."
                )

        except InvalidDataError as exception:
            raise InvalidDataError(
                f"Fold {fold}, params={params!r}: {exception}"
            ) from exception

        scores.append(score)

    return tuple(scores)