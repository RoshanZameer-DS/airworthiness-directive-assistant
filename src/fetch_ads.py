"""Download a sample of FAA airworthiness directives from the Federal Register API.

Public API, no key. Raw texts go to data/raw (git-ignored); only metadata is kept in results.
"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path

API = "https://www.federalregister.gov/api/v1/documents.json"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FIELDS = ["title", "document_number", "publication_date", "effective_on", "html_url",
          "full_text_xml_url", "citation", "abstract"]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ad-assistant-portfolio/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_ads(since, until, want):
    out, page = [], 1
    while len(out) < want:
        q = [("conditions[agencies][]", "federal-aviation-administration"),
             ("conditions[type][]", "RULE"), ("conditions[term]", '"Airworthiness Directives"'),
             ("conditions[publication_date][gte]", since), ("conditions[publication_date][lte]", until),
             ("per_page", "100"), ("page", str(page)), ("order", "newest")]
        q += [("fields[]", f) for f in FIELDS]
        d = json.loads(get(API + "?" + urllib.parse.urlencode(q)))
        out += [r for r in d["results"] if r["title"].startswith("Airworthiness Directives")]
        if page >= d["total_pages"]:
            break
        page += 1
        time.sleep(0.5)
    return out[:want]


if __name__ == "__main__":
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    ads = list_ads("2026-01-01", "2026-12-11", want)
    (RAW / "ads_meta.json").write_text(json.dumps(ads, ensure_ascii=False, indent=1), encoding="utf-8")
    for i, a in enumerate(ads):
        f = RAW / "xml" / (a["document_number"] + ".xml")
        if not f.exists():
            f.write_bytes(get(a["full_text_xml_url"]))
            time.sleep(0.3)
        if i % 50 == 0:
            print(i, a["document_number"], a["title"], flush=True)
    print("done", len(ads))
