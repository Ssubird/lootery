"""R1: crawl the official announcement list (cwl.gov.cn 通知公告) and save every 派奖 / rule
announcement for 双色球 and 快乐8.  Read-only; direct connection (the local proxy is rate-limited).

Output: D:\\lootery\\rawdata\\official\\index.json  +  one .txt per announcement.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = "https://www.cwl.gov.cn/xxgk/tzgg/"
OUT = Path(r"D:\lootery\rawdata\official")
OUT.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
KEYS = ("派奖", "双色球", "快乐8", "游戏规则")


def get(url: str) -> str | None:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"})
            return opener.open(req, timeout=40).read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001 - network errors are reported, not hidden
            last = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"  FAILED {url}: {last}")
    return None


def strip(text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


items: dict[str, dict] = {}
page = 1
while True:
    url = BASE if page == 1 else f"{BASE}index_{page}.shtml"
    text = get(url)
    if text is None:
        break
    found = 0
    for href, label in re.findall(r'<a[^>]*href="(/c/\d{4}/\d{2}/\d{2}/\d+\.shtml)"[^>]*>(.*?)</a>', text, flags=re.S):
        title = strip(label)
        found += 1
        if any(k in title for k in KEYS):
            full = urllib.parse.urljoin(BASE, href)
            date = "-".join(re.search(r"/c/(\d{4})/(\d{2})/(\d{2})/", href).groups())
            items.setdefault(full, {"url": full, "date": date, "title": re.sub(r"\s*\d{4}-\d{2}-\d{2}$", "", title)[:120]})
    last_page = max([int(v) for v in re.findall(r"index_(\d+)\.shtml", text)] or [1])
    print(f"page {page}/{last_page}: {found} links, kept {len(items)} so far", flush=True)
    if page >= last_page or found == 0:
        break
    page += 1
    time.sleep(0.4)

saved = 0
for it in sorted(items.values(), key=lambda v: v["date"]):
    name = OUT / (it["date"] + "_" + it["url"].rsplit("/", 1)[1].replace(".shtml", ".txt"))
    it["file"] = name.name
    if not name.exists():
        body = get(it["url"])
        if body is None:
            continue
        text = strip(body)
        start = text.find("来源：")
        end = text.find("相关阅读")
        name.write_text(text[max(0, start):end if end > 0 else None], encoding="utf-8")
        saved += 1
        time.sleep(0.3)
(OUT / "index.json").write_text(json.dumps(sorted(items.values(), key=lambda v: v["date"]), ensure_ascii=False, indent=1), encoding="utf-8")
print(f"announcements kept: {len(items)}; newly downloaded: {saved}")
for it in sorted(items.values(), key=lambda v: v["date"]):
    print(f"  {it['date']}  {it['title']}")
