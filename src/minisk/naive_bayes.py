"""TV3 · C12. GaussianNB phân loại bằng prior và mật độ chuẩn của từng lớp."""

import math
from typing import Self

import numpy as np

from minisk.base import Classifier
from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_X_y


class GaussianNB(Classifier):
    """Naive Bayes với giả định mỗi cột độc lập và có phân phối chuẩn trong từng lớp.

    Mọi phương sai được cộng thêm var_smoothing nhân với phương sai lớn nhất
    trong các cột của X để không chia cho 0. Nếu mọi cột đều hằng thì cộng
    thẳng var_smoothing, khi đó lớp có prior lớn nhất thắng.
    """

    # Chỉ có giá trị sau khi gọi fit, mỗi hàng ứng với một nhãn trong classes_
    class_prior_: Array
    theta_: Array
    var_: Array

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        super().__init__(var_smoothing=var_smoothing)
        self._validate_param("var_smoothing", var_smoothing)

    @property
    def var_smoothing(self) -> float:
        """Hệ số làm trơn phương sai."""
        value = self._params["var_smoothing"]
        assert isinstance(value, (int, float))
        return float(value)

    def _validate_param(self, key: str, value: object) -> None:
        """Chỉ cho phép var_smoothing là số dương hữu hạn, không nhận bool."""
        # NaN so sánh luôn sai nên cũng bị loại ở điều kiện cuối
        if key == "var_smoothing" and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < value < math.inf
        ):
            raise InvalidDataError(f"var_smoothing phải là số dương hữu hạn, nhận {value!r}")

    def fit(self, X: Array, y: Array) -> Self:
        """Học prior, trung bình và phương sai của từng lớp rồi trả về self."""
        self._is_fitted = False
        X, y = check_X_y(X, y)
        is_constant = np.all(X == X[0], axis=0)
        max_var = 1.0 if is_constant.all() else float(X.var(axis=0).max())

        self.classes_ = np.unique(y)
        groups = [X[y == label] for label in self.classes_]
        self.class_prior_ = np.array([len(group) / len(X) for group in groups])
        self.theta_ = np.array([group.mean(axis=0) for group in groups])
        # var mặc định ddof=0, lớp chỉ có một mẫu cho phương sai 0 trước khi làm trơn
        self.var_ = np.array([group.var(axis=0) for group in groups])
        # mean và var của cột hằng như 0.1 bị lệch do làm tròn, gán lại để mọi lớp giống hệt nhau
        self.theta_[:, is_constant] = X[0, is_constant]
        self.var_[:, is_constant] = 0.0
        self.var_ += self.var_smoothing * max_var
        # X quá lớn làm phương sai thành inf hoặc NaN, X quá nhỏ làm phương sai về 0
        if not np.all(np.isfinite(self.var_) & (self.var_ > 0)):
            raise InvalidDataError("Phương sai vượt giới hạn của float64, cần chuẩn hóa X trước")

        self.n_features_in_ = X.shape[1]
        self._is_fitted = True
        return self

    def _class_scores(self, X: Array) -> Array:
        """Cộng log prior và log mật độ của các cột, mỗi hàng một mẫu, mỗi cột một nhãn.

        Log mật độ ở từng cột của X được tính so với lớp cao nhất. Trừ cùng một số ở
        mọi lớp không đổi nhãn thắng.
        """
        # Dùng log vì tích nhiều mật độ nhỏ sẽ về 0 ở mọi lớp. Mảng có dạng (lớp, mẫu, cột)
        log_density = np.array(
            [
                -0.5 * (np.log(2 * np.pi * var) + (X - theta) ** 2 / var)
                for theta, var in zip(self.theta_, self.var_, strict=True)
            ]
        )
        if not np.all(np.isfinite(log_density)):
            raise InvalidDataError("X quá xa dữ liệu đã học, log mật độ vượt giới hạn của float64")
        # Mẫu xa cho log mật độ cỡ -1e17, cộng thẳng thì mất log prior và các cột khác
        log_density -= log_density.max(axis=0)
        scores: Array = np.log(self.class_prior_) + log_density.sum(axis=2).T
        return scores
