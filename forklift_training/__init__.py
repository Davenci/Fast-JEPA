"""Train Fast-JEPA through its existing training modules."""

import sys
from pathlib import Path

training_root = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(training_root))
