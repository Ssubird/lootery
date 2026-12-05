"""Read-only web helper: search (Bing CN) or fetch a page as text, bypassing the local proxy."""
import html
import re
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    raw = opener.open(req, timeout=40).read()
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip(text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


mode, arg = sys.argv[1], sys.argv[2]
if mode == "search":
    page = get("https://cn.bing.com/search?q=" + urllib.parse.quote(arg))
    for block in re.findall(r'<li class="b_algo".*?</li>', page, flags=re.S)[:8]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if m:
            print("-", strip(m.group(2)))
            print("  ", m.group(1)[:160])
            print("  ", strip(block)[:330])
elif mode == "apis":
    page = get(arg)
    print(arg, len(page))
    for m in sorted(set(re.findall(r"""["'](/cwl_admin/[^"']+)["']""", page)))[:40]:
        print("  api:", m)
    for m in sorted(set(re.findall(r"""src=["']([^"']+\.js[^"']*)["']""", page)))[:40]:
        print("  js:", urllib.parse.urljoin(arg, m))
elif mode == "grep":
    page = get(arg)
    pat = sys.argv[3]
    for m in re.finditer(pat, page):
        a, b = max(0, m.start() - 160), min(len(page), m.end() + 260)
        print("...", page[a:b].replace("\n", " "), "...")
        print("-" * 20)
elif mode == "raw":
    page = get(arg)
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    print(page[start:start + size])
elif mode == "links":
    page = get(arg)
    keys = sys.argv[3].split("|") if len(sys.argv) > 3 else []
    seen = set()
    for href, label in re.findall(r'<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.S):
        label = strip(label)
        if (not keys or any(k in label for k in keys)) and (href, label) not in seen:
            seen.add((href, label))
            print(urllib.parse.urljoin(arg, href), "|", label[:90])
else:
    text = strip(get(arg))
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 3500
    key = sys.argv[5] if len(sys.argv) > 5 else None
    if key and key in text:
        start = max(0, text.index(key) - 200)
    print(text[start:start + size])
