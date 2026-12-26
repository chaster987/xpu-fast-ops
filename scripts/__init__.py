"""Allow `python -m scripts.<tool>` in a checkout before editable installation."""
from pathlib import Path
import sys

_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
