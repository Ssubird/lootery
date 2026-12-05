"""K4: KL8 promotion (派奖) forensics: bonus table from the announcement + draw notices."""
import html
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
RAW = r"D:\lootery\rawdata"

t = open(RAW + r"\kl8_promo2026.html", encoding="utf-8", errors="replace").read()
i = t.find("具体如下表")
seg = t[i - 200:i + 8000]
print("IMG near table:", re.findall(r'<img[^>]+src="([^"]+)"', seg)[:5])
for tb in re.findall(r"<table.*?</table>", seg, flags=re.S)[:2]:
    for tr in re.findall(r"<tr.*?</tr>", tb, flags=re.S):
        cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", td))).strip()
                 for td in re.findall(r"<t[dh].*?</t[dh]>", tr, flags=re.S)]
        print(" | ".join(cells))

k = json.load(open(RAW + r"\kl8_notice100.json", encoding="utf-8"))["result"]
print(len(k), "kl8 draws", k[-1]["code"], "..", k[0]["code"])
for code in ("2026250", "2026264", "2026265"):
    x = [y for y in k if y["code"] == code]
    if not x:
        continue
    x = x[0]
    print("\n==", code, {kk: str(v)[:260] for kk, v in x.items() if kk not in ("prizegrades", "red", "content")})
    print("prizegrades n =", len(x["prizegrades"]))
    print(json.dumps(x["prizegrades"], ensure_ascii=False)[:2600])
