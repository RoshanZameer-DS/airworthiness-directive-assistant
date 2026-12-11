import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunk import kind_of, parse_ad, split_long
from retrieve import Retriever, tokenize

XML = """<RULE><PREAMB><SUM><HD SOURCE="HED">SUMMARY:</HD><P>The FAA is adopting an AD for Acme Model A320-214 airplanes. AD 2026-01-02</P></SUM></PREAMB>
<SUPLINF><HD SOURCE="HED">SUPPLEMENTARY INFORMATION:</HD><HD SOURCE="HD1">Background</HD><P>Cracks were found in the wing rib.</P>
<HD SOURCE="HD1">Regulatory Findings</HD><P>Boilerplate about federalism that must be dropped.</P></SUPLINF>
<REGTEXT TITLE="14"><SECTION><SECTNO>39.13</SECTNO><REGTEXT TITLE="14">
<HD SOURCE="HD1">(c) Applicability</HD><P>This AD applies to Acme Model A320-214 airplanes, serial numbers 100 through 200.</P>
<HD SOURCE="HD1">(f) Compliance</HD><P>Within 500 flight hours after the effective date of this AD, inspect the wing rib.</P>
</REGTEXT></SECTION></REGTEXT></RULE>"""
META = {"document_number": "2026-00001", "title": "Airworthiness Directives; Acme Airplanes",
        "publication_date": "2026-01-05", "html_url": "https://example.test/ad"}


def chunks(tmp_path):
    f = tmp_path / "2026-00001.xml"
    f.write_text(XML, encoding="utf-8")
    return parse_ad(f, META)


def test_nested_section_headings_are_found(tmp_path):
    kinds = {c["kind"] for c in chunks(tmp_path)}
    assert {"applicability", "compliance", "background", "summary"} <= kinds


def test_boilerplate_is_dropped_and_ad_number_extracted(tmp_path):
    cs = chunks(tmp_path)
    assert all("federalism" not in c["text"] for c in cs)
    assert all(c["ad_number"] == "2026-01-02" for c in cs)
    assert all(c["indexed"].startswith("AD 2026-01-02 | Acme Airplanes") for c in cs)


def test_directive_text_is_marked_ad_text(tmp_path):
    cs = {c["kind"]: c["group"] for c in chunks(tmp_path)}
    assert cs["applicability"] == "ad_text" and cs["background"] == "preamble"


def test_split_long_respects_limit():
    parts = split_long(("Sentence number one. " * 200), limit=300)
    assert len(parts) > 1 and all(len(p) <= 300 for p in parts)


def test_kind_of():
    assert kind_of("(c) Applicability") == "applicability"
    assert kind_of("(j) Alternative Methods of Compliance (AMOCs)") == "amoc"


def test_tokenizer_keeps_model_designators_and_parts():
    t = tokenize("Model A320-214 airplanes")
    assert "a320-214" in t and "a320" in t and "214" in t


def test_retriever_finds_applicability_and_filters_by_kind(tmp_path):
    r = Retriever(chunks(tmp_path))
    top = r.search("which airplanes does the AD apply to A320-214", k=1)[0][1]
    assert top["kind"] in ("applicability", "summary")
    only = r.search("inspect the wing rib", k=3, kinds={"compliance"})
    assert only and all(c["kind"] == "compliance" for _, c in only)


def test_unknown_term_abstains_and_known_terms_pass(tmp_path):
    from retrieve import answer_search, build_vocab, intent_kinds
    r = Retriever(chunks(tmp_path))
    v = build_vocab(r.chunks)
    out = answer_search(r, v, "Is there an AD for the Piper PA-28-181?")
    assert out["abstain"] and "piper" in out["missing_terms"]
    assert not answer_search(r, v, "Which AD applies to A320-214 airplanes?")["abstain"]


def test_intent_routing_uses_only_the_question_stem():
    from retrieve import intent_kinds
    assert intent_kinds("Which AD replaced AD 2023-18-07?") == {"affected_ads"}
    long_q = "Which AD was prompted by " + "a long description " * 8 + "that mentions compliance time and replaced parts"
    assert intent_kinds(long_q) is None


def test_replaced_by_links():
    from supersede import replaced_by
    cs = [{"kind": "affected_ads", "ad_number": "2026-08-05", "text": "This AD replaces AD 2023-18-07, Amendment 39-22548."},
          {"kind": "affected_ads", "ad_number": "2026-01-01", "text": "None."},
          {"kind": "applicability", "ad_number": "2026-02-02", "text": "This AD replaces AD 2020-01-01."}]
    assert replaced_by(cs) == {"2023-18-07": ["2026-08-05"]}
