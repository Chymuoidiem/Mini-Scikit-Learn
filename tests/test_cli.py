"""TV3 · C09. Bổ sung kiểm tra hai dự đoán và MSE sau khi A06 hoàn tất."""

import subprocess
import sys


def test_package_starts() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "minisk"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert result.stdout.strip()
