"""TV3 · C09. Kiểm tra số liệu của python -m minisk khi chạy ngoài thư mục repo."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_demo_prints_expected_results(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "minisk"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr

    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        name, _, value = line.partition("=")
        fields[name] = value
    assert fields.keys() >= {"train_samples", "test_samples", "predictions", "mse"}, result.stdout

    assert int(fields["train_samples"]) == 4
    assert int(fields["test_samples"]) == 2
    np.testing.assert_allclose(json.loads(fields["predictions"]), [9, 11], rtol=0, atol=1e-8)
    assert 0 <= float(fields["mse"]) < 1e-10
