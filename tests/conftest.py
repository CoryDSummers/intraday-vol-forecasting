"""Path setup for the tests.

- The repo root goes on sys.path, so ``import ivol.<package>`` works from any folder.
- tests/ itself goes on sys.path for the bare helper import (``from causality_utils import ...``).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
