"""Entry point: python backtest.py run config/example_momentum.yaml | run-all | crosscheck

Puts src/ on the path itself, so it works without an editable install (Python 3.13+ on macOS
skips .pth files that the OS has flagged hidden, which happens inside .venv folders).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bt.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
