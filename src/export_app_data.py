"""Write the chunks the app needs (section text plus citation metadata) to app/chunks.jsonl.gz."""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chunk import build_corpus

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    chunks = build_corpus(ROOT / "data" / "raw")
    with gzip.open(ROOT / "app" / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(len(chunks), "chunks written")
