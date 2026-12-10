"""Run the full ML pipeline: forecasting -> recommendations -> segmentation."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fashion_ml import forecast, recommend, segment  # noqa: E402

if __name__ == "__main__":
    forecast.main()
    res = recommend.evaluate()
    (Path(__file__).resolve().parent / "reports" / "recommendation_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=2))
    segment.main()
