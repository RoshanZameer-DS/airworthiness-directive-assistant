"""Section-aware chunking of FAA airworthiness directives (Federal Register XML).

One chunk = one headed section of the AD (for example "(c) Applicability"), split on paragraph
boundaries if long. Every chunk keeps its AD number, maker, section and source URL so an
answer can always cite where it came from. Boilerplate sections are dropped.
"""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_CHARS = 1500

# Sections that carry no airworthiness content (legal boilerplate).
DROP = re.compile(r"authority for this rulemaking|regulatory findings|list of subjects|the amendment|"
                  r"authority:|^agency|^action", re.I)

# Canonical kind from the section heading, so retrieval can be filtered or evaluated by section.
KINDS = [
    ("applicability", r"applicability"),
    ("compliance", r"^\(?[a-z]?\)?\s*compliance"),
    ("required_actions", r"required actions|actions required|inspection|replacement|modification"),
    ("unsafe_condition", r"unsafe condition"),
    ("effective_date", r"effective date"),
    ("affected_ads", r"affected ads"),
    ("subject", r"^\(?[a-z]?\)?\s*subject"),
    ("exceptions", r"exceptions?|special flight|parts installation|prohibition|reporting"),
    ("amoc", r"alternative methods|amoc"),
    ("material", r"material incorporated|related information|additional information|contact"),
    ("costs", r"costs? of compliance|cost"),
    ("comments", r"comment|request|disagree|support"),
    ("background", r"background|discussion|conclusion"),
    ("summary", r"^summary|^dates"),
]


def kind_of(heading):
    h = heading.lower().strip()
    for name, pat in KINDS:
        if re.search(pat, h):
            return name
    return "other"


def _text(e):
    return re.sub(r"\s+", " ", "".join(e.itertext())).strip()


def split_long(text, limit=MAX_CHARS):
    """Split on sentence-ish boundaries so no chunk exceeds the limit (except one huge sentence)."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.;:])\s+", text):
        if cur and len(cur) + len(sent) + 1 > limit:
            parts.append(cur)
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        parts.append(cur)
    return parts


def parse_ad(xml_path, meta):
    root = ET.parse(xml_path).getroot()
    full = _text(root)
    m = re.search(r"\bAD (\d{4}-\d{2}-\d{2})\b", full)
    ad_no = m.group(1) if m else None
    title = meta.get("title", "")
    maker = re.sub(r"^Airworthiness Directives;\s*", "", title)
    base = {"doc_number": meta["document_number"], "ad_number": ad_no, "maker": maker,
            "published": meta.get("publication_date"), "url": meta.get("html_url")}

    sections = []  # (kind_group, heading, text)
    for tag, head in (("SUM", "Summary"), ("EFFDATE", "Dates")):
        for e in root.iter(tag):
            ps = [_text(p) for p in e.findall("P")]
            if any(ps):
                sections.append(("preamble", head, " ".join(ps)))
    sections += _walk_doc(root)

    chunks = []
    for group, heading, body in sections:
        if DROP.search(heading) or len(body) < 25:
            continue
        if re.match(r"^\([a-z]{1,2}\)\s", heading):
            group = "ad_text"  # lettered paragraphs are the directive itself, wherever the XML nests them
        for i, part in enumerate(split_long(body)):
            head = f"AD {ad_no} | {maker} | {heading}"
            chunks.append({**base, "group": group, "section": heading, "kind": kind_of(heading),
                           "part": i, "text": part, "indexed": f"{head}. {part}"})
    return chunks


def _walk_doc(root):
    """Walk the document body, recursing through SECTION/REGTEXT/SUPLINF containers."""
    out, state = [], {"group": None, "head": None, "buf": []}

    def flush():
        if state["head"] is not None and state["buf"]:
            out.append((state["group"], state["head"], " ".join(state["buf"])))
        state["head"], state["buf"] = None, []

    def walk(el):
        for child in el:
            tag = child.tag
            if tag == "PREAMB":
                continue
            if tag in ("SUPLINF", "REGTEXT"):
                flush()
                prev = state["group"]
                state["group"] = "preamble" if tag == "SUPLINF" else "ad_text"
                walk(child)
                flush()
                state["group"] = prev
            elif tag == "EXTRACT":
                # Some ADs put the directive text in an EXTRACT outside REGTEXT.
                flush()
                prev = state["group"]
                state["group"] = prev or "ad_text"
                walk(child)
                flush()
                state["group"] = prev
            elif tag in ("SECTION", "PART"):
                walk(child)
            elif tag == "HD":
                if child.attrib.get("SOURCE") == "HED":
                    continue
                flush()
                state["head"] = _text(child)
            elif tag in ("P", "FP", "GPOTABLE") and state["head"] is not None and state["group"]:
                t = _text(child)
                if t:
                    state["buf"].append(t)

    walk(root)
    flush()
    return out


def build_corpus(raw_dir):
    raw = Path(raw_dir)
    metas = {m["document_number"]: m for m in json.loads((raw / "ads_meta.json").read_text(encoding="utf-8"))}
    chunks = []
    for f in sorted((raw / "xml").glob("*.xml")):
        if f.stem in metas:
            chunks += parse_ad(f, metas[f.stem])
    return [c for c in chunks if c["ad_number"]]
