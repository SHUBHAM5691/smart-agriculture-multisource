"""Clean-process entry point for the native XGBoost yield model."""

import json
import sys

from prediction.real_predictors import RealYieldModel


def main() -> int:
    inputs = json.load(sys.stdin)
    result = RealYieldModel().predict(inputs)
    json.dump(result, sys.stdout, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
