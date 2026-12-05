"""Retrieve and archive frontier papers via arXiv & Crossref APIs (matched by exact ID)."""
from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = "lootery-super-research/1.0"

ARXIV_QUERIES = [
    ("Bayesian Online Changepoint Detection", "0710.3742"),
    ("Determinantal Point Processes for Machine Learning (Kulesza & Taskar)", "1207.6083"),
    ("Learning Nonsymmetric Determinantal Point Processes", "1905.12962"),
    ("Set Transformer: Permutation-Invariant Neural Networks", "1810.00825"),
    ("Test-Time Training under Distribution Shifts", "1909.13231"),
    ("TabPFN Small Tabular Foundation Model", "2207.01848"),
    ("Smart Predict then Optimize (Elmachtoub & Grigas)", "1710.08005"),
    ("Strongly Adaptive Online Learning (Daniely et al.)", "1502.04440"),
]

CROSSREF_QUERIES = [
    ("Determinantal Point Processes for Machine Learning", "Determinantal Point Processes for Machine Learning Kulesza Taskar"),
    ("Tracking the Best Expert", "Tracking the best expert Herbster Warmuth"),
    ("Plackett-Luce Permutation & Ranking Models", "Neural Plackett-Luce ranking loss"),
    ("Pari-Mutuel Lottery Crowding & Conscious Selection", "Number preferences in lotteries Wang van Loon"),
]


def get_url(url: str) -> bytes:
    for handlers in ([urllib.request.ProxyHandler({})], []):
        try:
            opener = urllib.request.build_opener(*handlers)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return opener.open(req, timeout=20).read()
        except Exception:
            continue
    raise RuntimeError(f"Failed to fetch {url}")


def main() -> None:
    papers = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "arxiv": [], "crossref": []}
    id_list = ",".join(aid for _, aid in ARXIV_QUERIES)
    raw = get_url(f"http://export.arxiv.org/api/query?id_list={id_list}")
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    by_id = {}
    for e in root.findall("a:entry", ns):
        full_id = e.find("a:id", ns).text.strip()
        short_id = full_id.split("/abs/")[-1].split("v")[0]
        by_id[short_id] = e
    for topic, aid in ARXIV_QUERIES:
        e = by_id.get(aid)
        if e is None:
            continue
        title = " ".join(e.find("a:title", ns).text.split())
        authors = [a.find("a:name", ns).text for a in e.findall("a:author", ns)[:4]]
        pub = e.find("a:published", ns).text[:10]
        summary = " ".join(e.find("a:summary", ns).text.split())
        papers["arxiv"].append({
            "topic": topic, "arxiv_id": aid, "url": f"https://arxiv.org/abs/{aid}",
            "title": title, "authors": authors, "published": pub, "abstract": summary[:600]
        })
        print(f"[arXiv {aid}] {title} ({pub})")

    for topic, q in CROSSREF_QUERIES:
        u = "https://api.crossref.org/works?rows=2&query=" + urllib.parse.quote(q)
        data = json.loads(get_url(u).decode("utf-8", errors="replace"))
        items = []
        for w in data["message"]["items"]:
            items.append({
                "title": (w.get("title") or [""])[0],
                "year": (w.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "doi": "https://doi.org/" + w["DOI"] if w.get("DOI") else None,
                "authors": [a.get("family", "") for a in (w.get("author") or [])[:4]],
                "cited": w.get("is-referenced-by-count"),
            })
        papers["crossref"].append({"topic": topic, "query": q, "results": items})
        if items:
            print(f"[Crossref] {items[0]['title']} ({items[0]['year']}) -> {items[0]['doi']}")

    (HERE / "literature_20261204.json").write_text(json.dumps(papers, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
