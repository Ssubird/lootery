"""S3: summarise the official draw notices (cwl.gov.cn API dump) -- promotion (派奖) state."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def num(v):
    try:
        return int(str(v).replace(",", "") or 0)
    except ValueError:
        return 0


d = json.load(open(r"D:\lootery\rawdata\ssq_notice30.json", encoding="utf-8"))["result"]
print(len(d), "SSQ draws")
print(f"{'code':>8} {'date':>10} {'sales':>7} {'pool':>8} {'N1':>3} {'P1':>10} {'N2':>4} {'P2':>8} | {'二等特别注数':>6} {'单注':>8} {'下期派奖':>10} | {'N6':>10} {'翻番注数':>10} {'占比':>6} | notes")
tot6 = tot2 = 0
rows = []
for x in reversed(d):
    g = {p["type"]: p for p in x["prizegrades"]}
    n6, zj6 = num(g[6]["typenum"]), num(x.get("zj6"))
    z2, m2 = num(x.get("z2add")), num(x.get("m2add"))
    tot6 += zj6 * 5
    tot2 += z2 * m2
    note = " ".join(str(x.get(k) or "")[:30] for k in ("specialRuleInfo", "prizeSpecialInfo", "msg", "fyjCount", "addmoney"))
    rows.append((x["code"], num(x["sales"]), zj6, n6, z2, num(g[2]["typenum"])))
    print(f"{x['code']:>8} {x['date'][:10]:>10} {num(x['sales']) / 1e6:>7.1f} {num(x['poolmoney']) / 1e6:>8.1f} {g[1]['typenum']:>3} {g[1]['typemoney']:>10} "
          f"{g[2]['typenum']:>4} {g[2]['typemoney']:>8} | {z2:>6} {m2:>8} {str(x.get('addmoney2') or ''):>10} | {n6:>10} {zj6:>10} {(zj6 / n6 if n6 else 0):>6.1%} | {note.strip()}")
print(f"\n六等奖翻番奖 已派出 {tot6 / 1e6:.1f}M；二等奖特别奖 已派出 {tot2 / 1e6:.1f}M")
on = [r for r in rows if r[2] > 0]
if on:
    print(f"派奖期数 {len(on)}（{on[0][0]}..{on[-1][0]}），翻番注数占六等奖比例 {sum(r[2] for r in on) / sum(r[3] for r in on):.1%}，"
          f"二等奖特别奖注数占二等奖比例 {sum(r[4] for r in on) / sum(r[5] for r in on):.1%}")
    per = [r[2] * 5 for r in on]
    print(f"翻番奖每期消耗 均值 {sum(per) / len(per) / 1e6:.1f}M，最近3期 {sum(per[-3:]) / 3 / 1e6:.1f}M")
    print("keys in a notice:", sorted(d[0].keys()))

kl8_path = Path(r"D:\lootery\rawdata\kl8_notice100.json")
if kl8_path.exists():
    k = json.loads(kl8_path.read_text(encoding="utf-8"))["result"]
    flagged = [x["code"] for x in k if any(x.get(f) for f in ("msg", "specialRuleInfo", "prizeSpecialInfo", "addmoney", "addmoney2"))]
    print(f"\nKL8: {len(k)} draws {k[-1]['code']}..{k[0]['code']}; draws with any special/promo flag: {flagged or 'none'}")
    print("KL8 latest pools:", {f: k[0].get(f) for f in ("poolmoney", "sales", "addmoney", "msg")})
