"""Train Fast-JEPA on forklift data without changing its model internals."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "rolling_cache"))

from forklift_training.run import main  # noqa: E402

if __name__ == "__main__":
    main()
