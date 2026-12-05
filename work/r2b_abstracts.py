"""R2b: pull abstracts (OpenAlex) for the references the plan leans on, plus a few targeted queries."""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UA = "lootery-research/0.1 (mailto:research@example.org)"
DOIS = [
    "10.1111/jeea.12147", "10.1017/s1930297500003089", "10.1111/j.1467-985x.2011.00693.x", "10.1017/jdm.2023.23",
    "10.4169/000298910x474952", "10.1090/s0002-9939-1972-0309574-5", "10.1017/s0021900200002813", "10.1111/1467-9884.00315",
]
QUERIES = [
    "Dubins Savage how to gamble if you must inequalities for stochastic processes",
    "optimal control of favorable games with a time limit Kulldorff",
    "lottery numbers prediction machine learning randomness cannot predict",
    "lotto popular numbers expected value unpopular combinations strategy rollover",
]


def fetch(url: str):
    for handlers in ([], [urllib.request.ProxyHandler({})]):
        try:
            op = urllib.request.build_opener(*handlers)
            return json.loads(op.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=45).read().decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001
            err = exc
    print("  failed:", err)
    return None


def abstract(w) -> str:
    inv = w.get("abstract_inverted_index") or {}
    words = sorted((pos, word) for word, poss in inv.items() for pos in poss)
    return " ".join(word for _, word in words)


for doi in DOIS:
    w = fetch("https://api.openalex.org/works/https://doi.org/" + doi)
    if not w:
        continue
    print(f"\n[{w.get('publication_year')}] {w.get('title')}  (doi:{doi}, cited {w.get('cited_by_count')})")
    print("   " + (abstract(w)[:900] or "(no abstract in OpenAlex)"))
for q in QUERIES:
    data = fetch("https://api.openalex.org/works?per-page=5&search=" + urllib.parse.quote(q))
    print(f"\n== {q}")
    for w in (data or {}).get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        print(f"   [{w.get('publication_year')}] {w.get('title')} — {src} — cited {w.get('cited_by_count')} — {w.get('doi')}")
