"""K1: data audit, prize-table history, realised RTP per play, public ticket volume."""
from __future__ import annotations

import numpy as np
from scipy import stats

from common import KL8_TIERS, hyper_pmf, kl8_matrix, load_kl8

rows = load_kl8()
mat = kl8_matrix(rows)
n = len(rows)
print(f"periods {n}: {rows[0]['period']} {rows[0]['date']} .. {rows[-1]['period']} {rows[-1]['date']}")
print("rows with tier data:", sum(1 for r in rows if r["tiers"]))

# --- prize table history for xuan3/4/5 (and anything that ever changed)
print("\n== prize table changes (per-ticket prize as published) ==")
prev = {}
for r in rows:
    for key, (cnt, prize) in r["tiers"].items():
        if key == (10, 10):
            continue
        if prize <= 0:
            continue
        if key in prev and prev[key] != prize:
            print(f"  {r['period']} {r['date']}  xuan{key[0]} hit{key[1]}: {prev[key]} -> {prize}")
        prev[key] = prize

print("\n== current table and exact RTP (2 yuan/ticket) ==")
last = rows[-1]["tiers"]
first = rows[0]["tiers"]
for play, hits in KL8_TIERS:
    pmf = hyper_pmf(play)
    cur = sum(pmf[h] * last[(play, h)][1] for h in hits if (play, h) != (10, 10)) / 2
    old = sum(pmf[h] * first[(play, h)][1] for h in hits if (play, h) != (10, 10)) / 2
    extra = " (+top floating tier 5,000,000 cap: %.4f)" % (pmf[10] * 5e6 / 2) if play == 10 else ""
    print(f"  xuan{play:<2} RTP launch {old:.4%}  now {cur:.4%}{extra}")

# --- implied ticket volume per play: winners / P(hit)
print("\n== implied tickets per draw by play (median, last 100 draws) ==")
vol = {}
for play, hits in KL8_TIERS:
    pmf = hyper_pmf(play)
    est = []
    for r in rows[-100:]:
        w = sum(r["tiers"][(play, h)][0] for h in hits)
        p = sum(pmf[h] for h in hits)
        est.append(w / p)
    vol[play] = float(np.median(est))
tot = sum(vol.values())
for play, v in vol.items():
    print(f"  xuan{play:<2} {v:>12,.0f} tickets  {v / tot:6.1%}   (sales check: total*2 = {tot * 2:,.0f} vs sales median {np.median([r['sales'] for r in rows[-100:]]):,.0f})" if play == 10 else f"  xuan{play:<2} {v:>12,.0f} tickets  {v / tot:6.1%}")

# --- the public's realised hit rate vs theory (xuan5): does the crowd beat random?
print("\n== crowd realised vs theoretical (all periods) ==")
for play in (3, 4, 5):
    hits = dict(KL8_TIERS)[play]
    pmf = hyper_pmf(play)
    top, low = hits[0], hits[-1]
    ratio = []
    for r in rows:
        if not r["tiers"]:
            continue
        a, b = r["tiers"][(play, top)][0], r["tiers"][(play, low)][0]
        if b > 0:
            ratio.append((a / b) / (pmf[top] / pmf[low]))
    ratio = np.array(ratio)
    print(f"  xuan{play}: (hit{top}/hit{low} winners) / theory  median {np.median(ratio):.3f}  mean {ratio.mean():.3f}")

# --- randomness audit on the refreshed data
print("\n== randomness audit, refreshed data ==")
cnt = mat.sum(0)
chi = ((cnt - n * 0.25) ** 2 / (n * 0.25)).sum() * (79 / 80) / 0.75  # hypergeometric-corrected
print(f"  marginal chi2 (df79) {chi:.2f} p={1 - stats.chi2.cdf(chi, 79):.3f}  min {cnt.min()} max {cnt.max()} exp {n * 0.25:.1f}")
ov = (mat[1:] * mat[:-1]).sum(1)
print(f"  consecutive overlap mean {ov.mean():.4f} (exp 5) z={(ov.mean() - 5) / (ov.std(ddof=1) / np.sqrt(len(ov))):+.2f}")
for lag in (2, 3, 5, 7, 10, 20, 30):
    o = (mat[lag:] * mat[:-lag]).sum(1)
    print(f"  lag {lag:>2} overlap mean {o.mean():.4f} z={(o.mean() - 5) / (o.std(ddof=1) / np.sqrt(len(o))):+.2f}")
# structure stats vs exact null via simulation
rng = np.random.default_rng(1)
sim = np.zeros((20000, 80), dtype=np.int8)
for i in range(20000):
    sim[i, rng.choice(80, 20, replace=False)] = 1


def feats(m):
    idx = np.arange(1, 81)
    s = (m * idx).sum(1)
    odd = m[:, ::2].sum(1)
    small = m[:, :40].sum(1)
    consec = (m[:, 1:] * m[:, :-1]).sum(1)
    zone = m.reshape(len(m), 8, 10).sum(2)
    return {"sum": s, "odd": odd, "small(1-40)": small, "consecutive pairs": consec,
            "zone max": zone.max(1), "zone min": zone.min(1), "tail max": m.reshape(len(m), 8, 10).sum(1).max(1)}


fa, fs = feats(mat), feats(sim)
for k in fa:
    a, s = fa[k], fs[k]
    ks = stats.ks_2samp(a, s)
    print(f"  {k:<18} real mean {a.mean():8.3f} sd {a.std():6.3f} | null mean {s.mean():8.3f} sd {s.std():6.3f} | KS p={ks.pvalue:.3f}")
