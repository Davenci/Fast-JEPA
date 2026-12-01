"""Measure held-out forklift plan errors from a trained Fast-JEPA checkpoint."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "rolling_cache"))

from forklift_training.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
