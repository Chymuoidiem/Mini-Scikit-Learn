"""TV1 · A14. Quản lý tệp JSON dùng để lưu trạng thái mô hình."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import TracebackType
from typing import IO, ClassVar, Literal, Self

from minisk.errors import InvalidDataError

type State = dict[str, object]


def _finite_float(token: str) -> float:
    """Chặn cả NaN, Infinity và số quá lớn như 1e999."""
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Số không hữu hạn: {token}")
    return value


class JsonModelFile:
    """Đọc hoặc ghi một đối tượng JSON trong khối with."""

    FORMAT_VERSION: ClassVar[int] = 1

    def __init__(self, path: Path, mode: Literal["r", "w"]) -> None:
        if mode not in ("r", "w"):
            raise InvalidDataError("Chế độ mở tệp phải là 'r' hoặc 'w'.")

        self._path = path
        self._mode = mode
        self._file: IO[str] | None = None
        self._written = False

    def __enter__(self) -> Self:
        if self._file is not None:
            raise RuntimeError("Tệp đang mở.")

        if self._mode == "r":
            self._file = self._path.open("r", encoding="utf-8")
        else:
            self._file = NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._path.parent, delete=False
            )
            self._written = False
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exception: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        handle = self._file
        self._file = None

        if handle is None:
            return
        if self._mode == "r":
            handle.close()
            return
        
        temp_path = Path(handle.name)
        try:
            handle.close()
            if exc_type is None and self._written:
                temp_path.replace(self._path)
        finally:
            temp_path.unlink(missing_ok=True)
        
    def _require_file(self, mode: Literal["r", "w"]) -> IO[str]:
        if self._file is None or self._file.closed:
            raise RuntimeError("Tệp chưa mở hoặc đã đóng. Hãy dùng with.")
        if self._mode != mode:
            raise InvalidDataError(f"Thao tác này cần chế độ '{mode}'.")
        return self._file

    def read(self) -> State:
        """Đọc JSON, để phần phục hồi mô hình kiểm tra version và các trường."""
        handle = self._require_file("r")
        handle.seek(0)
        try:
            state: object = json.load(
                handle, parse_constant=_finite_float, parse_float=_finite_float
            )
        except ValueError as exception:
            raise InvalidDataError(f"JSON không hợp lệ trong {self._path}.") from exception

        if not isinstance(state, dict):
            raise InvalidDataError("Gốc của tệp JSON phải là một đối tượng.")
        return state

    def write(self, state: State) -> None:
        """Ghi một trạng thái JSON thuần, không tự chuyển đổi mô hình hoặc mảng."""
        handle = self._require_file("w")
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise InvalidDataError("Trạng thái phải là dict có khóa chuỗi.")
        try:
            text = json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2)
        except (TypeError, ValueError) as exception:
            raise InvalidDataError("Không thể mã hóa trạng thái thành JSON.") from exception
        
        self._written = False
        handle.seek(0)
        handle.write(text)
        handle.truncate()
        self._written = True
        
    def __repr__(self) -> str:
        return f"JsonModelFile(path={self._path!r}, mode={self._mode!r})"
