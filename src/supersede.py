"""Which ADs in the corpus have been replaced by a newer AD in the corpus.

The "(b) Affected ADs" paragraph says "This AD replaces AD X" or "supersedes AD X". Only links
between ADs inside this corpus can be found, so the absence of a link does NOT mean an AD is in force.
"""
import re
from collections import defaultdict

PAT = re.compile(r"\b(?:replaces|supersedes|revises)\s+(?:AD\s+)?(\d{4}-\d{2}-\d{2})", re.I)


def replaced_by(chunks):
    """Return {old_ad_number: [newer_ad_numbers]} for links found in 'Affected ADs' chunks."""
    out = defaultdict(set)
    for c in chunks:
        if c["kind"] == "affected_ads":
            for old in PAT.findall(c["text"]):
                if old != c["ad_number"]:
                    out[old].add(c["ad_number"])
    return {k: sorted(v) for k, v in out.items()}
