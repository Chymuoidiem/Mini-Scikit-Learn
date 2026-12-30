"""TV2 · B11. Đọc hai bộ dữ liệu hồi quy và Iris từ tệp CSV cục bộ."""

import csv
from pathlib import Path

from minisk.errors import InvalidDataError
from minisk.types import Array
from minisk.validation import check_X, check_X_y

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REGRESSION_COLUMNS = ("x", "constant", "y")
IRIS_FEATURE_COLUMNS = ("sepal_length", "sepal_width", "petal_length", "petal_width")
IRIS_TARGET_COLUMN = "species"


def _resolve_path(path: Path | str | None, default_name: str) -> Path:
    return DATA_DIR / default_name if path is None else Path(path)


def _read_csv_rows(csv_path: Path, expected_columns: tuple[str, ...]) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise InvalidDataError(f"Tệp dữ liệu rỗng hoặc thiếu dòng tiêu đề: {csv_path.name}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        missing = [col for col in expected_columns if col not in fieldnames]
        if missing:
            raise InvalidDataError(
                f"Thiếu cột bắt buộc trong {csv_path.name}: {', '.join(missing)}"
            )

        reader.fieldnames = fieldnames
        rows: list[dict[str, str]] = []
        for idx, raw_row in enumerate(reader, start=1):
            if None in raw_row:
                raise InvalidDataError(f"Hàng {idx} trong {csv_path.name} dư cột so với tiêu đề")
            if not any(value and value.strip() for value in raw_row.values()):
                continue
            for col in expected_columns:
                if raw_row.get(col) is None:
                    raise InvalidDataError(
                        f"Hàng {idx} trong {csv_path.name} thiếu giá trị ở cột {col}"
                    )
            rows.append(raw_row)

    if not rows:
        raise InvalidDataError(f"Tệp dữ liệu không có dòng mẫu nào: {csv_path.name}")
    return rows


def _parse_float(raw: str, column: str, row_index: int) -> float:
    text = raw.strip()
    if not text:
        raise InvalidDataError(f"Giá trị rỗng ở cột {column}, hàng {row_index}")
    try:
        return float(text)
    except ValueError as exc:
        raise InvalidDataError(
            f"Không thể đổi giá trị {text!r} ở cột {column}, hàng {row_index}"
        ) from exc


def load_regression(path: Path | str | None = None) -> tuple[Array, Array]:
    """Đọc bộ hồi quy sáu mẫu từ CSV, trả về (X, y) kiểu float64."""
    csv_path = _resolve_path(path, "regression.csv")
    rows = _read_csv_rows(csv_path, REGRESSION_COLUMNS)

    features = [
        [
            _parse_float(row["x"], "x", idx),
            _parse_float(row["constant"], "constant", idx),
        ]
        for idx, row in enumerate(rows, start=1)
    ]
    targets = [_parse_float(row["y"], "y", idx) for idx, row in enumerate(rows, start=1)]
    return check_X_y(features, targets)


def load_iris(path: Path | str | None = None) -> tuple[Array, list[str]]:
    """Đọc bộ Iris từ CSV, tách riêng ma trận đặc trưng X và danh sách nhãn species."""
    csv_path = _resolve_path(path, "iris.csv")
    expected = (*IRIS_FEATURE_COLUMNS, IRIS_TARGET_COLUMN)
    rows = _read_csv_rows(csv_path, expected)

    features: list[list[float]] = []
    labels: list[str] = []
    for idx, row in enumerate(rows, start=1):
        features.append([_parse_float(row[col], col, idx) for col in IRIS_FEATURE_COLUMNS])
        label = row[IRIS_TARGET_COLUMN].strip()
        if not label:
            raise InvalidDataError(f"Nhãn lớp rỗng ở cột {IRIS_TARGET_COLUMN}, hàng {idx}")
        labels.append(label)

    X = check_X(features)
    return X, labels
