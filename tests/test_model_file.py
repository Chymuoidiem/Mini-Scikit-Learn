"""TV1 · A14. Kiểm tra vòng đời tệp, lỗi và đọc lại JSON."""

import json
from pathlib import Path

import pytest

from minisk.errors import InvalidDataError
from minisk.persistence import JsonModelFile, State


def test_round_trip_utf8(tmp_path: Path) -> None:
    path = tmp_path / "mô hình.json"
    assert JsonModelFile.FORMAT_VERSION == 1
    state: State = {
        "version": JsonModelFile.FORMAT_VERSION,
        "type": "LinearRegression",
        "params": {"fit_intercept": True},
        "state": {"coef_": [2.0, 0.0], "intercept_": 1.0, "n_features_in_": 2},
        "note": "Hồi quy",
    }
    writer = JsonModelFile(path, "w")
    assert not path.exists()
    assert path.name in repr(writer)
    with writer as opened:
        assert opened is writer
        opened.write(state)
        handle = opened._file
    assert handle is not None and handle.closed
    assert "Hồi quy" in path.read_text(encoding="utf-8")
    with JsonModelFile(path, "r") as reader:
        assert reader.read() == state


def test_missing_file(tmp_path: Path) -> None:
    reader = JsonModelFile(tmp_path / "missing.json", "r")
    with pytest.raises(FileNotFoundError), reader:
        pytest.fail("Không thể vào khối with nếu mở tệp thất bại.")


def test_malformed_json_keeps_cause_and_closes_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"version":', encoding="utf-8")
    with pytest.raises(InvalidDataError) as error, JsonModelFile(path, "r") as reader:
        handle = reader._file
        reader.read()
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
    assert handle is not None and handle.closed


def test_read_outside_context(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text("{}", encoding="utf-8")
    reader = JsonModelFile(path, "r")
    with pytest.raises(RuntimeError, match="with"):
        reader.read()
    with reader:
        assert reader.read() == {}
    with pytest.raises(RuntimeError, match="đã đóng"):
        reader.read()


def test_exception_inside_with_propagates_and_closes_file(tmp_path: Path) -> None:
    original = RuntimeError("Lỗi thử nghiệm")
    with pytest.raises(RuntimeError) as error, JsonModelFile(tmp_path / "m.json", "w") as f:
        handle = f._file
        raise original
    assert error.value is original
    assert handle is not None and handle.closed


@pytest.mark.parametrize("mode", ["a", "rb", "w+", ""])
def test_invalid_mode(tmp_path: Path, mode: str) -> None:
    with pytest.raises(InvalidDataError, match="Chế độ"):
        JsonModelFile(tmp_path / "m.json", mode)  


def test_wrong_operation(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    with JsonModelFile(path, "w") as writer:
        with pytest.raises(InvalidDataError, match="chế độ 'r'"):
            writer.read()
        writer.write({})
    with JsonModelFile(path, "r") as reader:
        with pytest.raises(InvalidDataError, match="chế độ 'w'"):
            reader.write({})
        assert reader.read() == {}


@pytest.mark.parametrize("text", ["[]", "null", '{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}'])
def test_reject_invalid_state_on_read(tmp_path: Path, text: str) -> None:
    path = tmp_path / "m.json"
    path.write_text(text, encoding="utf-8")
    with JsonModelFile(path, "r") as reader, pytest.raises(InvalidDataError):
        reader.read()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object()])
def test_reject_invalid_state_on_write(tmp_path: Path, value: object) -> None:
    with JsonModelFile(tmp_path / "m.json", "w") as writer, pytest.raises(InvalidDataError):
        writer.write({"value": value})


def test_repeated_write_replaces_document(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    with JsonModelFile(path, "w") as writer:
        writer.write({"long_key": [1, 2, 3]})
        writer.write({})
    assert json.loads(path.read_text(encoding="utf-8")) == {}


def test_nested_enter_does_not_lose_outer_file(tmp_path: Path) -> None:
    with JsonModelFile(tmp_path / "m.json", "w") as writer:
        with pytest.raises(RuntimeError, match="đang mở"), writer:
            pytest.fail("Không được mở lồng cùng một đối tượng.")
        writer.write({})


def test_reject_non_string_key(tmp_path: Path) -> None:
    with (
        JsonModelFile(tmp_path / "m.json", "w") as writer,
        pytest.raises(InvalidDataError, match="khóa chuỗi"),
    ):
        writer.write({1: "khóa số"})  


def test_read_twice_in_same_context(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text('{"version": 1}', encoding="utf-8")
    with JsonModelFile(path, "r") as reader:
        assert reader.read() == {"version": 1}
        assert reader.read() == {"version": 1}


def test_nan_does_not_destroy_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    original = b'{"version": 1}\n'
    path.write_bytes(original)
    with pytest.raises(InvalidDataError), JsonModelFile(path, "w") as writer:
        writer.write({"state": {"coef_": [float("nan")]}})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_exception_after_write_keeps_original(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text('{"version": 1}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Dừng"), JsonModelFile(path, "w") as writer:
        writer.write({"version": 2})
        raise RuntimeError("Dừng")
    assert path.read_text(encoding="utf-8") == '{"version": 1}'
    assert list(tmp_path.iterdir()) == [path]


def test_existing_file_replaced_only_after_success(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text('{"old": true}', encoding="utf-8")
    writer = JsonModelFile(path, "w")
    with writer:
        writer.write({"new": True})
        assert json.loads(path.read_text(encoding="utf-8")) == {"old": True}
    with writer:
        pass
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": True}
    assert list(tmp_path.iterdir()) == [path]
