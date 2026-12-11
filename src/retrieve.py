"""Retrieval baselines over AD chunks: BM25, TF-IDF cosine, and reciprocal-rank fusion.

No neural model and no paid API: this is the lexical baseline any later embedding model must beat.
"""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

# Keeps model designators like "a320-214" whole AND adds their parts ("a320", "214").
_TOK = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
STOP = set("the a an of to and or in on for is are be by with as at this that it from any all".split())


def tokenize(text):
    out = []
    for t in _TOK.findall(text.lower()):
        if t in STOP:
            continue
        out.append(t)
        if re.search(r"[-./]", t):
            out += [p for p in re.split(r"[-./]", t) if p and p not in STOP]
    return out


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        docs = [c["indexed"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                     ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.mat = self.tfidf.fit_transform(docs)

    def scores(self, query, method):
        if method == "bm25":
            return np.asarray(self.bm25.get_scores(tokenize(query)))
        if method == "tfidf":
            return (self.mat @ self.tfidf.transform([query]).T).toarray().ravel()
        raise ValueError(method)

    def search(self, query, k=5, method="hybrid", kinds=None):
        if method == "hybrid":
            fused = np.zeros(len(self.chunks))
            for m in ("bm25", "tfidf"):
                order = np.argsort(-self.scores(query, m))
                ranks = np.empty(len(order))
                ranks[order] = np.arange(1, len(order) + 1)
                fused += 1.0 / (60 + ranks)
            s = fused
        else:
            s = self.scores(query, method)
        idx = np.argsort(-s)
        out = []
        for i in idx:
            if kinds and self.chunks[i]["kind"] not in kinds:
                continue
            out.append((float(s[i]), self.chunks[i]))
            if len(out) == k:
                break
        return out


# ---- query understanding: fixed rules, written down so they can be audited -----------------------
# Intent routing: some questions are about one section type. Restricting the search to that section
# type is a design choice (rules were written after seeing the first evaluation; see README).
INTENTS = [
    ("affected_ads", re.compile(r"\b(replace[sd]?|supersede[sd]?|superseding|replacing)\b", re.I)),
    ("effective_date", re.compile(r"\beffective date\b|\bwhen (does|did|is|was) .*(effective|take effect)", re.I)),
    ("applicability", re.compile(r"\b(applies to|apply to|applicable to|applicability)\b", re.I)),
    ("compliance", re.compile(r"\b(how soon|compliance time|within how|by when)\b", re.I)),
]


def intent_kinds(query):
    stem = query[:90]  # routing words belong to the question stem, not to a long description inside it
    for kind, pat in INTENTS:
        if pat.search(stem):
            return {kind}
    return None


# Words that are part of the question, not of the subject being asked about.
QUESTION_WORDS = set("which what when where how who why does did do is was are were there any ad ads "
                     "directive directives airworthiness apply applies applicable replaced replace "
                     "effective date prompted model airplane airplanes aircraft".split())


def unknown_terms(query, vocab):
    """Query terms that appear nowhere in the corpus. If the user names a product the corpus has
    never mentioned, the honest answer is 'not found in this corpus', not the nearest-looking text."""
    out = []
    for t in _TOK.findall(query.lower()):
        if t in STOP or t in QUESTION_WORDS or len(t) < 3:
            continue
        parts = [p for p in re.split(r"[-./]", t) if p]
        if t not in vocab and not all(p in vocab for p in parts):
            out.append(t)
    return out


def build_vocab(chunks):
    v = set()
    for c in chunks:
        v.update(tokenize(c["indexed"]))
    return v


def answer_search(retriever, vocab, query, k=5):
    """Full baseline pipeline: abstain on unknown terms, else route by intent and rank with the hybrid."""
    missing = unknown_terms(query, vocab)
    if missing:
        return {"abstain": True, "missing_terms": missing, "results": []}
    kinds = intent_kinds(query)
    res = retriever.search(query, k=k, method="hybrid", kinds=kinds)
    if not res and kinds:
        res = retriever.search(query, k=k, method="hybrid")
    return {"abstain": False, "missing_terms": [], "results": res}
