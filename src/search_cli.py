import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from chunk import build_corpus
from retrieve import Retriever

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "inspection of fuel tank wiring Boeing 737"
    r = Retriever(build_corpus(Path(__file__).resolve().parents[1] / "data" / "raw"))
    for s, c in r.search(q, k=5):
        print(f"{s:.4f}  AD {c['ad_number']}  [{c['section']}]  {c['maker'][:40]}\n    {c['text'][:200]}")
