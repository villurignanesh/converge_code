from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIRS = [
    '/Users/villu/Documents/RA_work/LLM_for_SE/IJCNN_26/convergecode/generated_project/.sa/iter_1/cand_0/generated_project/src'
]
for src in SRC_DIRS:
    if src not in sys.path:
        sys.path.insert(0, src)
