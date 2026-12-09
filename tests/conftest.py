import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def store():
    from adagent.index.store import CreativeStore
    path = ROOT / "data" / "creatives.jsonl"
    if not path.exists():
        pytest.skip("run `python data/generate_corpus.py && python -m adagent.mining.pipeline` first")
    return CreativeStore.load(path)
