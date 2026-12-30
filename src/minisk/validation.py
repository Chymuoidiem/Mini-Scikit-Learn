"""TV2 · B02, B10. Kiểm tra dữ liệu, trạng thái fit và số đặc trưng."""

import numpy as np
from numpy.typing import ArrayLike

from minisk.errors import InvalidDataError, NotFittedError
from minisk.types import Array


def _reject_bool_or_complex(values: object, name: str) -> None:
    if isinstance(values, (bool, np.bool_)):
        raise InvalidDataError(f"{name} phải chứa dữ liệu số, không nhận kiểu bool")
    if isinstance(values, (complex, np.complexfloating)):
        raise InvalidDataError(f"{name} phải chứa số thực, không nhận số phức")
    if isinstance(values, np.ndarray):
        if values.dtype.kind == "b":
            raise InvalidDataError(f"{name} phải chứa dữ liệu số, không nhận kiểu bool")
        if values.dtype.kind == "c":
            raise InvalidDataError(f"{name} phải chứa số thực, không nhận số phức")
        if values.dtype.kind == "O":
            for item in values.flat:
                _reject_bool_or_complex(item, name)
        return
    if isinstance(values, (list, tuple)):
        for item in values:
            _reject_bool_or_complex(item, name)


def _to_float_array(values: ArrayLike, name: str) -> Array:
    _reject_bool_or_complex(values, name)
    try:
        raw = np.asarray(values)
        if raw.dtype.kind == "b":
            raise InvalidDataError(f"{name} phải chứa dữ liệu số, không nhận kiểu bool")
        if raw.dtype.kind == "c":
            raise InvalidDataError(f"{name} phải chứa số thực, không nhận số phức")
        arr: Array = np.asarray(raw, dtype=np.float64)
    except InvalidDataError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidDataError(f"Không thể chuyển {name} sang mảng float64") from exc
    return arr


def check_X(X: ArrayLike) -> Array:
    """Kiểm tra X là ma trận 2D khác rỗng và chỉ chứa giá trị hữu hạn."""
    arr = _to_float_array(X, "X")
    if arr.ndim != 2:
        raise InvalidDataError(
            f"X phải là mảng 2D dạng (n_samples, n_features), nhận được {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise InvalidDataError(
            f"X không được rỗng, cần ít nhất 1 mẫu và 1 cột, nhận được {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise InvalidDataError("X không được chứa NaN hoặc vô cực")
    return arr


def check_X_y(X: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
    """Kiểm tra cặp X (2D) và y (1D) khớp số mẫu và chỉ chứa giá trị hữu hạn."""
    X_arr = check_X(X)
    y_arr = _to_float_array(y, "y")
    if y_arr.ndim != 1:
        raise InvalidDataError(
            f"y phải là vectơ 1D dạng ({X_arr.shape[0]},), nhận được {y_arr.shape}"
        )
    if y_arr.shape[0] != X_arr.shape[0]:
        raise InvalidDataError(
            f"Số mẫu của X và y không khớp: {X_arr.shape[0]} != {y_arr.shape[0]}, "
            f"mong đợi y có dạng ({X_arr.shape[0]},)"
        )
    if not np.all(np.isfinite(y_arr)):
        raise InvalidDataError("y không được chứa NaN hoặc vô cực")
    return X_arr, y_arr


def check_is_fitted(is_fitted: bool) -> None:
    """Báo lỗi nếu mô hình hoặc bộ biến đổi chưa gọi fit() thành công."""
    if not is_fitted:
        raise NotFittedError("Cần gọi fit() trước khi dự đoán hoặc biến đổi.")


def check_n_features(X: Array, n: int) -> None:
    """Kiểm tra số cột của X khớp số đặc trưng n đã học."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise InvalidDataError("Số đặc trưng n phải là số nguyên dương")
    if X.ndim != 2:
        raise InvalidDataError(
            f"X phải là mảng 2D dạng (n_samples, {n}), nhận được {X.shape}"
        )
    if X.shape[1] != n:
        raise InvalidDataError(f"X có {X.shape[1]} cột, mong đợi {n} cột đã học")
