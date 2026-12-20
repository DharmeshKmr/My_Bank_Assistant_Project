"""Build / refresh the vector index and pre-parse the transaction files.

    python scripts/ingest.py            # incremental (only new/changed files)
    python scripts/ingest.py --rebuild  # re-embed everything
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from banking_ai.bootstrap import load_resources  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    res = load_resources(force_reindex=a.rebuild)
    print(res.kb.list_documents())
