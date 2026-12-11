"""Build the evaluation question set from the corpus (fixed seed, silver labels).

Gold answers are computed from the directive text itself, so they are as reliable as the text
but NOT hand-checked by an expert, and lexical overlap with the source is a known bias.
Question types:
  problem       - find the AD from the unsafe condition it addresses
  applicability - which AD(s) apply to a given model
  supersession  - which AD replaced a given older AD
  date          - effective date of a named AD (answer string kept for answer-extraction tests)
  unanswerable  - product or topic that is not in the corpus; the right behaviour is to abstain
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chunk import build_corpus

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(7)

# (question subject, key terms that must appear NOWHERE in the corpus for the question to count as unanswerable)
ABSENT = [("Piper PA-28-181 Archer", ["piper", "pa-28"]), ("Beechcraft King Air 350", ["beechcraft"]),
          ("Boeing 737 MAX 8", ["737 max"]), ("Continental IO-550 piston engine", ["io-550"]),
          ("Diamond DA40 airplanes", ["da40"]), ("Mooney M20 airplanes", ["mooney"]),
          ("Cirrus SF50 Vision Jet", ["sf50"]), ("Hartzell HC-E4A propeller", ["hc-e4a"]),
          ("Ilyushin Il-96", ["ilyushin", "il-96"]), ("Antonov An-124 landing gear", ["antonov", "an-124"]),
          ("Sukhoi Superjet 100", ["sukhoi", "superjet"]), ("Comac C919", ["comac", "c919"]),
          ("Tecnam P2008", ["tecnam"]), ("Quest Kodiak 100", ["kodiak"])]
OFFTOPIC = ["What is the capital of France?", "How do I bake sourdough bread?", "Best settings for a home wifi router"]


def main():
    chunks = build_corpus(ROOT / "data" / "raw")
    alltext = " ".join(c["text"].lower() for c in chunks)
    by = defaultdict(list)
    for c in chunks:
        by[c["ad_number"]].append(c)
    qs = []

    # problem questions
    pool = []
    for ad, cs in by.items():
        for c in cs:
            if c["kind"] == "unsafe_condition":
                m = re.search(r"prompted by ([^.]{40,260})\.", c["text"])
                if m:
                    pool.append((ad, c, m.group(1)))
                break
    rng.shuffle(pool)
    for ad, c, clause in pool[:20]:
        qs.append({"type": "problem", "question": f"Which airworthiness directive was prompted by {clause}?",
                   "gold_ads": [ad], "gold_kind": "unsafe_condition"})

    # applicability questions: model strings that appear in an Applicability chunk
    models = defaultdict(set)
    for ad, cs in by.items():
        for c in cs:
            if c["kind"] == "applicability":
                for m in re.findall(r"Model\s+([A-Z0-9][A-Za-z0-9\-/\+]{2,}[0-9])", c["text"]):
                    models[m].add(ad)
    cand = [m for m, a in models.items() if 1 <= len(a) <= 4 and re.search(r"\d", m)]
    rng.shuffle(cand)
    for m in cand[:15]:
        qs.append({"type": "applicability", "question": f"Is there an airworthiness directive that applies to model {m}?",
                   "gold_ads": sorted(models[m]), "gold_kind": "applicability"})

    # supersession questions
    repl = defaultdict(set)
    for ad, cs in by.items():
        for c in cs:
            if c["kind"] == "affected_ads":
                for old in re.findall(r"replaces AD (\d{4}-\d{2}-\d{2})", c["text"]):
                    repl[old].add(ad)
    cand = [o for o, a in repl.items() if len(a) == 1]
    rng.shuffle(cand)
    for old in cand[:10]:
        qs.append({"type": "supersession", "question": f"Which airworthiness directive replaced AD {old}?",
                   "gold_ads": sorted(repl[old]), "gold_kind": "affected_ads"})

    # effective-date questions
    ads = [ad for ad, cs in by.items() if any(c["kind"] == "effective_date" and c["group"] == "ad_text" for c in cs)]
    rng.shuffle(ads)
    n = 0
    for ad in ads:
        c = next(c for c in by[ad] if c["kind"] == "effective_date" and c["group"] == "ad_text")
        m = re.search(r"effective ([A-Z][a-z]+ \d{1,2}, \d{4})", c["text"])
        if m:
            qs.append({"type": "date", "question": f"What is the effective date of AD {ad}?", "gold_ads": [ad],
                       "gold_kind": "effective_date", "gold_answer": m.group(1)})
            n += 1
        if n == 10:
            break

    # unanswerable questions: keep only products absent from the corpus
    for subject, keys in ABSENT:
        if all(k not in alltext for k in keys):
            qs.append({"type": "unanswerable", "question": f"Is there an airworthiness directive for the {subject}?", "gold_ads": []})
        else:
            print("dropped (key term present in corpus):", subject)
    for q in OFFTOPIC:
        qs.append({"type": "unanswerable", "question": q, "gold_ads": []})
    for i, q in enumerate(qs):
        q["id"] = f"Q{i + 1:03d}"
    out = ROOT / "results" / "eval_questions.json"
    out.write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(len(qs), Counter(q["type"] for q in qs))


if __name__ == "__main__":
    main()
