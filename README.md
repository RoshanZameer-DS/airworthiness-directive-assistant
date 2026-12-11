# Airworthiness Directive Assistant

Ask a question about FAA airworthiness directives and get back the exact section of the directive that answers it, with its AD number and a link to the source. It is a search aid built to be checked: every result is the directive's own text, nothing is paraphrased, and it says "not found" instead of guessing.

**Live app: https://airworthiness-directive-assistant.streamlit.app/**

**It is a search aid, never an airworthiness decision.** Whether a directive applies to a particular aircraft depends on serial numbers, modifications and service history that this tool does not see.

## What it does

- Splits each directive into its numbered sections ((c) Applicability, (f) Compliance, (b) Affected ADs, ...) and indexes each with its AD number and maker, so a result can cite exactly where it came from.
- Searches with BM25 and TF-IDF fused by reciprocal rank. No AI model writes the answers and no paid API is involved.
- Routes questions by their wording: "which AD replaced ..." looks in the Affected-ADs sections, "applies to model ..." in Applicability, and so on.
- Refuses when the question names a term that appears nowhere in the corpus, and says which term. It warns when a directive has been replaced by a newer one in the corpus.

## How well it works

71 questions built from the directive text with a fixed random seed (55 answerable, 16 about products that are not in the corpus). Each cell is the right directive at rank 1 / within the top 5.

| Method | Find by problem (20) | Applicability (15) | Replaced-by (10) | Effective date (10) | All answerable (55) |
|---|---|---|---|---|---|
| BM25 | 95% / 100% | 67% / 93% | 100% / 100% | 100% / 100% | 89% / 98% |
| TF-IDF | 90% / 100% | 80% / 80% | 90% / 100% | 100% / 100% | 89% / 94% |
| Hybrid (fusion) | 90% / 100% | 80% / 93% | 90% / 100% | 100% / 100% | 89% / 98% |
| Full pipeline (routing + abstention) | 90% / 100% | 87% / 93% | 100% / 100% | 100% / 100% | 93% / 98% |

Abstention: 15/16 unanswerable questions refused, 0/55 real questions wrongly refused. The one it let through is an off-topic question whose words all exist somewhere in the corpus ("capital of France").

### Read these numbers with care

- **Silver labels, not expert labels.** Gold answers are computed from the directive text. Nobody checked them against an airworthiness engineer's judgement.
- **The questions share vocabulary with the text**, which flatters keyword search. Real users will phrase things differently, so expect lower performance on real questions.
- **I designed the routing and abstention rules while looking at this same question set**, so the full-pipeline row is optimistic. There is no held-out set yet.
- **One labelling mistake was caught and fixed during the work:** two "unanswerable" products (HondaJet, Boeing 767-300F) did have directives in the corpus. The question builder now requires the key terms to be absent from the corpus.
- **I did not try neural embeddings.** The keyword baseline was already strong on these questions, so a model download was not justified yet. The honest next test is a harder, human-written question set.

## Limits

- **A sample, not the whole book:** 298 Federal Register documents (293 distinct AD numbers) published 2026-02-02 to 2026-12-10. "Not found" never means "no directive exists".
- **Serial numbers and service bulletins are not read.** It finds the Applicability section for a model, but does not check whether a given serial number is in the affected range, or whether an embodied service bulletin or modification changes applicability. A person has to read the directive for those cases. A reader pointed this out; I have not tested it on such cases yet.
- **Replacement links are partial:** only replacements inside the sample are known (76 links found, 5 where the older directive is itself in the sample).
- **No summaries.** It returns text; it does not explain it.
- Independent project. Not affiliated with or endorsed by the FAA.

## Data and attribution

FAA airworthiness directives as published in the Federal Register (https://www.federalregister.gov), downloaded through its public API. They are US federal government works. The raw downloads are not stored in this repository; `src/fetch_ads.py` re-creates them. The app ships the section text it searches in `app/chunks.jsonl.gz`.

The code in this repository is released under the MIT License (see `LICENSE`).

## Run it

```
pip install -r requirements.txt
python src/fetch_ads.py 300        # downloads the sample into data/raw (git-ignored)
python src/export_app_data.py      # writes app/chunks.jsonl.gz
python src/make_eval.py            # builds results/eval_questions.json
python src/evaluate.py             # writes results/eval_results.json
python -m pytest -q tests
streamlit run app/streamlit_app.py
```

## Layout

`src/chunk.py` section-aware chunker · `src/retrieve.py` BM25 / TF-IDF / fusion, routing, abstention · `src/supersede.py` replacement links · `src/make_eval.py`, `src/evaluate.py` evaluation · `app/` Streamlit app · `results/` question set and scores · `tests/`
