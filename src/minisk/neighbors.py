"""TV3 · C11. KNeighborsClassifier phân loại theo phiếu của k điểm gần nhất."""

from typing import Self

import numpy as np

from minisk.base import Classifier
from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_X_y


class KNeighborsClassifier(Classifier):
    """Phân loại k láng giềng gần nhất theo khoảng cách Euclid, mỗi láng giềng một phiếu.

    Khoảng cách bằng nhau thì ưu tiên hàng đứng trước trong tập học.
    Số phiếu bằng nhau thì predict của lớp cha chọn nhãn nhỏ hơn.
    """

    # Chỉ có giá trị sau khi gọi fit
    X_train_: Array
    y_train_: Array

    def __init__(self, n_neighbors: int = 5) -> None:
        super().__init__(n_neighbors=n_neighbors)
        self._validate_param("n_neighbors", n_neighbors)

    @property
    def n_neighbors(self) -> int:
        """Số láng giềng được bỏ phiếu."""
        value = self._params["n_neighbors"]
        assert isinstance(value, int)
        return value

    def _validate_param(self, key: str, value: object) -> None:
        """Chỉ cho phép n_neighbors là số nguyên dương, không nhận bool."""
        # bool là lớp con của int nên phải loại riêng
        if key == "n_neighbors" and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise InvalidDataError(f"n_neighbors phải là số nguyên dương, nhận {value!r}")

    def fit(self, X: Array, y: Array) -> Self:
        """Ghi nhớ bản sao của X, y và các nhãn đã gặp rồi trả về self."""
        self._is_fitted = False
        X, y = check_X_y(X, y)
        if self.n_neighbors > X.shape[0]:
            raise InvalidDataError(
                f"n_neighbors={self.n_neighbors} lớn hơn số mẫu học {X.shape[0]}"
            )
        # check_X_y có thể trả lại chính mảng của người gọi nên phải copy
        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._is_fitted = True
        return self

    def _class_scores(self, X: Array) -> Array:
        """Đếm phiếu của k láng giềng, mỗi hàng một mẫu, mỗi cột một nhãn trong classes_."""
        scores: Array = np.zeros((X.shape[0], len(self.classes_)))
        for i, row in enumerate(X):
            distances = np.linalg.norm(self.X_train_ - row, axis=1)
            # stable giữ thứ tự trong tập học khi khoảng cách bằng nhau
            nearest = np.argsort(distances, kind="stable")[: self.n_neighbors]
            votes = self.y_train_[nearest]
            for j, label in enumerate(self.classes_):
                scores[i, j] = np.count_nonzero(votes == label)
        return scores
