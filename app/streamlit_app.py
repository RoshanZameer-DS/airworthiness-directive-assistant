import gzip
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retrieve import Retriever, answer_search, build_vocab, intent_kinds  # noqa: E402
from supersede import replaced_by  # noqa: E402

st.set_page_config(page_title="Airworthiness Directive Assistant", page_icon="✈", layout="wide")

MINT, VIOLET, PEACH, EDGE, MUTED = "#3DFFD3", "#9B7BFF", "#FF9F7A", "#3B2F5E", "#B9B0D9"
st.markdown(f"""<style>
.block-container {{padding-top: 3.4rem; max-width: 1180px;}}
.hero {{background:#1B1230;border:1px solid {EDGE};border-left:4px solid {MINT};border-radius:8px;padding:14px 18px;margin-bottom:14px}}
.hero h2 {{margin:0;font-size:1.5rem}} .hero p {{margin:4px 0 0;color:{MUTED};font-size:.95rem}}
.card {{background:#1B1230;border:1px solid {EDGE};border-radius:8px;padding:12px 16px;margin:10px 0}}
.card .top {{display:flex;gap:10px;flex-wrap:wrap;align-items:baseline;margin-bottom:6px}}
.adno {{color:{MINT};font-weight:700;font-size:1.05rem}} .sec {{color:{VIOLET};font-weight:600}}
.meta {{color:{MUTED};font-size:.82rem}} .warn {{color:{PEACH};font-size:.88rem;margin:4px 0}}
.card p {{margin:6px 0 0;line-height:1.5}}
.disc {{border-top:1px solid {EDGE};margin-top:18px;padding-top:8px;color:{MUTED};font-size:.82rem}}
.kpi {{background:#1B1230;border:1px solid {EDGE};border-radius:8px;padding:10px 14px;text-align:center}}
.kpi b {{font-size:1.8rem;color:{MINT}}} .kpi span {{display:block;color:{MUTED};font-size:.8rem}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Indexing directives...")
def load():
    with gzip.open(ROOT / "app" / "chunks.jsonl.gz", "rt", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    return chunks, Retriever(chunks), build_vocab(chunks), replaced_by(chunks)


chunks, retr, vocab, repl = load()
n_ads = len({c["ad_number"] for c in chunks})
ad_title = {c["ad_number"]: c["maker"] for c in chunks}
dates = sorted(c["published"] for c in chunks if c["published"])

st.markdown(f"""<div class="hero"><h2>Airworthiness Directive Assistant</h2>
<p>Search {n_ads} FAA airworthiness directives (published {dates[0]} to {dates[-1]}) and get the exact section back, with its source.
A search aid, never an airworthiness decision.</p></div>""", unsafe_allow_html=True)

tab_ask, tab_eval, tab_lim = st.tabs(["Ask", "How well does it work?", "Limits"])

EXAMPLES = ["", "Which airworthiness directive replaced AD 2023-18-07?",
            "Is there an airworthiness directive that applies to model A350-941?",
            "What is the effective date of AD 2026-10-04?",
            "Which AD requires inspection of IP8 and HP3 air tubes on Trent 7000 engines?",
            "Is there an airworthiness directive for the Piper PA-28-181 Archer?"]

with tab_ask:
    c1, c2 = st.columns([1, 2])
    ex = c1.selectbox("Try an example", EXAMPLES, format_func=lambda x: x or "Pick one, or type your own")
    q = c2.text_input("Your question", value=ex, placeholder="e.g. Which AD applies to Airbus A350-941 airplanes?")
    if q.strip():
        out = answer_search(retr, vocab, q.strip(), k=5)
        if out["abstain"]:
            terms = ", ".join(f"'{t}'" for t in out["missing_terms"])
            st.warning(f"No answer. These terms appear in none of the {n_ads} directives in this sample: {terms}. "
                       "The sample covers only part of the FAA's directives, so this does not mean no directive exists. "
                       "Check the FAA's Dynamic Regulatory System.")
        else:
            kinds = intent_kinds(q.strip())
            if kinds:
                st.caption(f"Looking in section type: {', '.join(sorted(kinds)).replace('_', ' ')}")
            seen = set()
            for score, c in out["results"]:
                newer = [a for a in repl.get(c["ad_number"], []) if a != c["ad_number"]]
                warn = f"<div class='warn'>Replaced by AD {', '.join(newer)} (in this sample): check the newer one.</div>" if newer else ""
                st.markdown(f"""<div class="card"><div class="top"><span class="adno">AD {c['ad_number']}</span>
<span class="sec">{c['section']}</span><span class="meta">{c['maker']} · published {c['published']} ·
<a href="{c['url']}" target="_blank">Federal Register</a></span></div>{warn}<p>{c['text'].replace('<', '&lt;')}</p></div>""",
                            unsafe_allow_html=True)
    st.markdown("<div class='disc'>Search results from a sample of published FAA directives. Not an airworthiness decision, "
                "not legal or safety advice. Always read the full directive and confirm it is current with the FAA.</div>",
                unsafe_allow_html=True)

with tab_eval:
    res = json.loads((ROOT / "results" / "eval_results.json").read_text(encoding="utf-8"))
    p = res["retrieval"]["pipeline"]["ALL"]
    ab = res["abstention"]["unknown_term_rule"]
    k1, k2, k3, k4 = st.columns(4)
    for col, val, lab in ((k1, f"{p['ad_hit@1']:.0%}", "right directive at rank 1"), (k2, f"{p['ad_hit@5']:.0%}", "right directive in top 5"),
                          (k3, ab["unanswerable_refused"], "no-answer questions refused"), (k4, ab["answerable_wrongly_refused"], "real questions wrongly refused")):
        col.markdown(f"<div class='kpi'><b>{val}</b><span>{lab}</span></div>", unsafe_allow_html=True)
    st.write("")
    types = ["problem", "applicability", "supersession", "date"]
    fig = go.Figure()
    for name, key, colour in (("Keyword search (BM25)", "bm25", VIOLET), ("Full pipeline", "pipeline", MINT)):
        fig.add_bar(name=name, x=[t for t in types], y=[res["retrieval"][key][t]["ad_hit@1"] * 100 for t in types], marker_color=colour,
                    text=[f"{res['retrieval'][key][t]['ad_hit@1'] * 100:.0f}%" for t in types], textposition="outside")
    fig.update_layout(barmode="group", height=360, yaxis=dict(range=[0, 118], title="Right directive at rank 1, %"),
                      legend=dict(orientation="h", y=1.12), margin=dict(t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#F2EEFF"))
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**{res['n_questions']} questions** ({res['n_answerable']} answerable, {res['n_questions'] - res['n_answerable']} with no answer in the sample), "
                "built from the directive text with a fixed random seed. Gold answers come from the text, not from an expert, and the "
                "questions share vocabulary with it, so real-world performance will be lower. I designed the routing and abstention rules "
                "while looking at these same questions, so the pipeline numbers are optimistic.")
    rows = [{"method": m, **{t: f"{v['ad_hit@1']:.0%} / {v['ad_hit@5']:.0%}" for t, v in d.items() if t != 'ALL'}, "all": f"{d['ALL']['ad_hit@1']:.0%} / {d['ALL']['ad_hit@5']:.0%}"}
            for m, d in res["retrieval"].items()]
    st.caption("Right directive at rank 1 / within the top 5")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if ab["not_refused"]:
        st.caption("Not refused although it has no answer: " + "; ".join(ab["not_refused"]))

with tab_lim:
    st.markdown(f"""
- **A sample, not the whole book.** {n_ads} directives published {dates[0]} to {dates[-1]}. Older directives, and any published after, are missing, so "not found" never means "no directive exists".
- **Search, not judgement.** Whether a directive applies to a given aircraft depends on serial numbers, modifications and service history. This tool can narrow a search; it cannot clear an aircraft.
- **It does not read serial-number ranges or service-bulletin status.** It finds the Applicability section for a model, but it does not check whether a given serial number falls inside the affected range, or whether a service bulletin or modification already embodied changes whether the directive applies. For those cases a person has to read the directive. This is the case the 67% to 87% applicability result does not cover.
- **Replacement links are partial.** It only knows about replacements inside the sample ({sum(o in ad_title for o in repl)} older directives here have a newer one in the sample).
- **No AI model writes the answers.** Results are the directive's own text, retrieved by keyword search. That keeps it free and auditable, and it cannot paraphrase wrongly. The cost is that it does not summarise.
- **Odd questions can slip through.** Abstention triggers on terms the sample has never seen; an off-topic question made only of words the sample contains (for example, the capital of France) is not refused.
- **Source:** FAA airworthiness directives as published in the Federal Register (federalregister.gov). Independent project, not affiliated with or endorsed by the FAA.
""")
