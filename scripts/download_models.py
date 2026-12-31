"""Download every model into ./models (about 2.3 GB). Files already there are kept."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docintel.download import main                      # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
