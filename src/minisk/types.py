"""TV1 · A02, A12. Kiểu dữ liệu dùng chung cho mô hình và tìm tham số."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]
type Indices = NDArray[np.intp]
type Scalar = bool | int | float | str
type Params = dict[str, Scalar]
type Grid = dict[str, Sequence[Scalar]]