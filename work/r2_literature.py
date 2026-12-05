"""R2: literature search through open scholarly APIs (OpenAlex, Crossref fallback).

Prints title / year / venue / DOI / citations for each query so the references used in the
plan are ones that were actually found online, not recalled from memory.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(r"D:\lootery\rawdata\official\literature.json")
UA = "lootery-research/0.1 (mailto:research@example.org)"
QUERIES = [
    ("选号流行度 / 浮动奖分摊", "lottery number popularity conscious selection pari-mutuel prize sharing"),
    ("彩民的赌徒谬误与热手", "predicting lotto numbers natural experiment gambler's fallacy hot hand fallacy"),
    ("彩民选号偏好模型", "combination preference model conscious selection lottery players"),
    ("必输游戏下达到目标的最优下注", "how to gamble if you must bold play subfair red-and-black optimal strategy"),
    ("限期内达到目标的最优下注", "reaching goals by a deadline optimal betting strategy maximize probability"),
    ("何时彩票期望为正（滚存/派奖）", "finding good bets in the lottery and why you shouldn't take them"),
    ("彩票开奖随机性检验", "statistical tests lottery draws randomness uniformity lotto numbers"),
    ("机器学习预测彩票号码", "lottery number prediction deep learning LSTM neural network evaluation"),
    ("Keno 数学", "keno probabilities expected value house edge analysis"),
    ("多重检验 / 数据窥探", "reality check for data snooping"),
]


if len(sys.argv) > 1:                         # ad-hoc queries: python r2_literature.py "query one" "query two"
    QUERIES = [(q, q) for q in sys.argv[1:]]
    OUT = OUT.with_name("literature_adhoc.json")


def fetch(url: str, proxied: bool):
    handlers = [] if proxied else [urllib.request.ProxyHandler({})]
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return json.loads(opener.open(req, timeout=45).read().decode("utf-8", errors="replace"))


def openalex(q: str):
    url = "https://api.openalex.org/works?per-page=6&search=" + urllib.parse.quote(q)
    for proxied in (True, False):
        try:
            data = fetch(url, proxied)
            rows = []
            for w in data.get("results", []):
                src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
                authors = ", ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:3])
                rows.append({"title": w.get("title"), "year": w.get("publication_year"), "venue": src, "authors": authors,
                             "doi": w.get("doi"), "cited": w.get("cited_by_count")})
            return rows, "openalex" + ("" if proxied else " (direct)")
        except Exception as exc:  # noqa: BLE001
            err = exc
    return None, f"openalex failed: {err}"


def crossref(q: str):
    url = "https://api.crossref.org/works?rows=6&query=" + urllib.parse.quote(q)
    for proxied in (True, False):
        try:
            data = fetch(url, proxied)
            rows = []
            for w in data["message"]["items"]:
                rows.append({"title": (w.get("title") or [""])[0], "year": (w.get("issued", {}).get("date-parts") or [[None]])[0][0],
                             "venue": (w.get("container-title") or [""])[0],
                             "authors": ", ".join((a.get("family") or "") for a in (w.get("author") or [])[:3]),
                             "doi": "https://doi.org/" + w["DOI"] if w.get("DOI") else None, "cited": w.get("is-referenced-by-count")})
            return rows, "crossref" + ("" if proxied else " (direct)")
        except Exception as exc:  # noqa: BLE001
            err = exc
    return None, f"crossref failed: {err}"


found = {}
for label, q in QUERIES:
    rows, source = openalex(q)
    if not rows:
        rows, source = crossref(q)
    print(f"\n== {label} | {q} | {source}")
    for r in rows or []:
        print(f"   [{r['year']}] {r['title']} — {r['authors']} — {r['venue']} — cited {r['cited']} — {r['doi']}")
    found[label] = {"query": q, "source": source, "results": rows}
OUT.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nsaved {OUT}")
