"""TV1 · A06. Demo hồi quy sáu mẫu với Pipeline."""

import numpy as np

from minisk.data import Dataset, train_test_split
from minisk.linear import LinearRegression
from minisk.metrics import mean_squared_error
from minisk.pipeline import Pipeline
from minisk.preprocessing import StandardScaler


def main() -> int:
    """Huấn luyện trên bốn mẫu đầu rồi dự đoán hai mẫu cuối."""
    x = np.arange(6, dtype=np.float64)
    X = np.column_stack((x, np.full_like(x, 7.0)))
    y = 2.0 * x + 1.0
    dataset = Dataset.from_arrays(X, y)
    split = train_test_split(dataset, test_size=2, shuffle=False)

    pipeline = Pipeline(steps=[StandardScaler()], model=LinearRegression())
    pipeline.fit(split.train.X, split.train.y)
    predictions = pipeline.predict(split.test.X)
    mse = mean_squared_error(split.test.y, predictions)

    print(f"train_samples={len(split.train)}")
    print(f"test_samples={len(split.test)}")
    print(f"predictions={predictions.tolist()}")
    print(f"mse={mse}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())