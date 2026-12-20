"""TV1 · A01. Kiểm tra các mô-đun có thể được nhập mà không chạy demo."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "minisk",
        "minisk.types",
        "minisk.base",
        "minisk.validation",
        "minisk.data",
        "minisk.preprocessing",
        "minisk.linear",
        "minisk.metrics",
        "minisk.pipeline",
    ],
)
def test_module_imports_without_output(module: str, capsys: pytest.CaptureFixture[str]) -> None:
    import_module(module)
    output = capsys.readouterr()
    assert not output.out
    assert not output.err
