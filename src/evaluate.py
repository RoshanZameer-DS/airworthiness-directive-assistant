"""Score the retrieval baselines on the evaluation questions and test abstention."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunk import build_corpus
from retrieve import Retriever, answer_search, build_vocab, tokenize

ROOT = Path(__file__).resolve().parents[1]
K = 5


def ad_rank(results, gold):
    seen = []
    for _, c in results:
        if c["ad_number"] not in seen:
            seen.append(c["ad_number"])
    for i, ad in enumerate(seen, 1):
        if ad in gold:
            return i
    return None


def auc(pos, neg):
    """P(score of an answerable question > score of an unanswerable one); ties count half."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main():
    r = Retriever(build_corpus(ROOT / "data" / "raw"))
    qs = json.loads((ROOT / "results" / "eval_questions.json").read_text(encoding="utf-8"))
    ans = [q for q in qs if q["gold_ads"]]
    res = {}
    for method in ("bm25", "tfidf", "hybrid"):
        per = defaultdict(lambda: {"n": 0, "hit1": 0, "hit5": 0, "rr": 0.0, "kind5": 0})
        for q in ans:
            hits = r.search(q["question"], k=50, method=method)
            rk = ad_rank(hits, set(q["gold_ads"]))
            top5 = hits[:K]
            kind_ok = any(c["ad_number"] in q["gold_ads"] and c["kind"] == q["gold_kind"] for _, c in top5)
            for key in (q["type"], "ALL"):
                d = per[key]
                d["n"] += 1
                d["hit1"] += rk == 1
                d["hit5"] += rk is not None and rk <= K
                d["rr"] += 1 / rk if rk else 0
                d["kind5"] += kind_ok
        res[method] = {t: {"n": d["n"], "ad_hit@1": round(d["hit1"] / d["n"], 3), "ad_hit@5": round(d["hit5"] / d["n"], 3),
                           "mrr": round(d["rr"] / d["n"], 3), "section_hit@5": round(d["kind5"] / d["n"], 3)}
                       for t, d in per.items()}

    # Abstention: does the top BM25 score separate answerable from unanswerable questions?
    def feats(q):
        s = r.search(q["question"], k=1, method="bm25")[0][0]
        n = max(1, len(set(tokenize(q["question"]))))
        return s, s / n

    F = {q["id"]: feats(q) for q in qs}
    abst = {}
    for name, ix in (("raw_top_score", 0), ("score_per_query_token", 1)):
        pos = [F[q["id"]][ix] for q in qs if q["gold_ads"]]
        neg = [F[q["id"]][ix] for q in qs if not q["gold_ads"]]
        abst[name] = {"auc": round(auc(pos, neg), 3)}
    # threshold chosen on even-indexed questions, tested on odd-indexed (so it is not tuned on its own test)
    tune = [q for i, q in enumerate(qs) if i % 2 == 0]
    test = [q for i, q in enumerate(qs) if i % 2 == 1]
    ix = 1 if abst["score_per_query_token"]["auc"] >= abst["raw_top_score"]["auc"] else 0
    pos_t = [F[q["id"]][ix] for q in tune if q["gold_ads"]]
    tau = float(np.percentile(pos_t, 10))  # keep about 90% of answerable questions
    kept = [F[q["id"]][ix] >= tau for q in test if q["gold_ads"]]
    refused = [F[q["id"]][ix] < tau for q in test if not q["gold_ads"]]
    abst["rule"] = {"feature": ["raw_top_score", "score_per_query_token"][ix], "threshold": round(tau, 3),
                    "answerable_kept_test": round(float(np.mean(kept)), 3), "unanswerable_refused_test": round(float(np.mean(refused)), 3),
                    "n_test_answerable": len(kept), "n_test_unanswerable": len(refused)}
    # Full pipeline (intent routing + unknown-term abstention), evaluated on the same questions.
    vocab = build_vocab(r.chunks)
    per = defaultdict(lambda: {"n": 0, "hit1": 0, "hit5": 0, "rr": 0.0, "kind5": 0})
    for q in ans:
        out_ = answer_search(r, vocab, q["question"], k=50)
        hits = out_["results"]
        rk = None if out_["abstain"] else ad_rank(hits, set(q["gold_ads"]))
        kind_ok = any(c["ad_number"] in q["gold_ads"] and c["kind"] == q["gold_kind"] for _, c in hits[:K])
        for key in (q["type"], "ALL"):
            d = per[key]
            d["n"] += 1
            d["hit1"] += rk == 1
            d["hit5"] += rk is not None and rk <= K
            d["rr"] += 1 / rk if rk else 0
            d["kind5"] += kind_ok
    res["pipeline"] = {t: {"n": d["n"], "ad_hit@1": round(d["hit1"] / d["n"], 3), "ad_hit@5": round(d["hit5"] / d["n"], 3),
                           "mrr": round(d["rr"] / d["n"], 3), "section_hit@5": round(d["kind5"] / d["n"], 3)}
                       for t, d in per.items()}
    unans = [q for q in qs if not q["gold_ads"]]
    refused = [q for q in unans if answer_search(r, vocab, q["question"])["abstain"]]
    falsely = [q for q in ans if answer_search(r, vocab, q["question"])["abstain"]]
    abst["unknown_term_rule"] = {"unanswerable_refused": f"{len(refused)}/{len(unans)}", "answerable_wrongly_refused": f"{len(falsely)}/{len(ans)}",
                                 "not_refused": [q["question"] for q in unans if q not in refused]}
    out = {"k": K, "n_questions": len(qs), "n_answerable": len(ans), "retrieval": res, "abstention": abst}
    (ROOT / "results" / "eval_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, d in res.items():
        print(m, {t: (v["ad_hit@1"], v["ad_hit@5"], v["section_hit@5"]) for t, v in d.items()})
    print(json.dumps(abst["unknown_term_rule"], indent=1))
    print(json.dumps(abst, indent=1))


if __name__ == "__main__":
    main()
