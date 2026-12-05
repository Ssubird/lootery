"""T3: composite ensemble over every trained model + the project's own lines, one sealed
test, tickets for 选3/选4/选5, and a forward ledger.

Base models   preds_t1 (trees / linear, hyper-parameter search), preds_t2a/b (networks),
              and the project's 命盘线 / 数据线 / 融合线 / 残差参考线.
Ensembles     all strictly causal, re-decided every 30-draw stage:
                mean_all            rank average of everything
                top5_alltime        average of the 5 models with the best AUC so far
                top5_trail120       ... over the trailing 120 draws (stage switching)
                hedge_1 / hedge_3   exponential weights on cumulative AUC
                stack_logit         logistic regression on the base ranks
                stack_lgb           gradient boosting on the base ranks
Protocol      the champion is chosen on development draws (before 2026001) by AUC and
              written to v2_registered.json; 2026 is scored once.  From then on every run
              appends the champion's picks for the next draw to ledger_v2.jsonl and settles
              the earlier ones — that file is the model's real record.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from math import comb
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

import autostage
import engine
import kfeat
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
WORK = Path(r"D:\lootery\work")
REGISTERED, LEDGER = WORK / "v2_registered.json", WORK / "ledger_v2.jsonl"
D = kfeat2.load()
mat, periods, target = D["mat"], D["periods"], D["target"]
T = len(mat)
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)

# ---------------------------------------------------------------- base models
P = autostage.load_base_preds(D)
names = list(P)
META = json.loads((WORK / "preds_t1.json").read_text(encoding="utf-8"))
R = np.stack([kfeat.rank01(P[n]) for n in names])                        # (M, T+1, 80)
M = len(names)
start = int(max(np.argmax(~np.isnan(R[i]).any(1)) for i in range(M)))
if np.isnan(R[:, start:]).any():
    raise SystemExit("a base model has gaps after its first scored draw")
A = np.full((M, T), np.nan)
for i in range(M):
    A[i, start:] = kfeat2.auc_per_draw(R[i], mat, np.arange(start, T), seed=i)
cumA = np.nancumsum(np.where(np.isnan(A), 0, A - 0.5), axis=1)

# ---------------------------------------------------------------- ensembles
E: dict[str, np.ndarray] = {"mean_all": R.mean(0)}
# Stage-adaptive family: every model that refits on a short trailing window or after every
# draw.  Grouped AFTER the 2026 test showed these were the ones that scored there, so its 2026
# numbers are not evidence; its forward ledger is.
ADAPTIVE = [n for n in names if n.startswith("online_") or n == "setattn_stage"
            or (n.startswith("lgb") and (META.get(n) or {}).get("window") == 200)]
E["adaptive_stage"] = R[[names.index(n) for n in ADAPTIVE]].mean(0)
# The 回归 rule on its own: fewest appearances over the previous 365 draws first.  Also picked
# after seeing 2026 (t5/t6), so it too is judged on the forward ledger only.
_cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
E["behind365"] = np.full((T + 1, 80), np.nan)
E["behind365"][365:] = -(_cs[365:] - _cs[:-365])
for name in ("top5_alltime", "top5_trail120", "hedge_1", "hedge_3", "stack_logit", "stack_lgb"):
    E[name] = np.full((T + 1, 80), np.nan)
WARM = start + 240
feat = np.transpose(R, (1, 2, 0))                                          # (T+1, 80, M)
for b in range(WARM, T + 1, engine.STEP):
    e = min(b + engine.STEP, T + 1)
    total = cumA[:, b - 1] - (cumA[:, start - 1] if start else 0)
    trail = cumA[:, b - 1] - cumA[:, b - 121]
    E["top5_alltime"][b:e] = R[np.argsort(-total)[:5], b:e].mean(0)
    E["top5_trail120"][b:e] = R[np.argsort(-trail)[:5], b:e].mean(0)
    for eta in (1, 3):
        w = np.exp(eta * (total - total.max()))
        E[f"hedge_{eta}"][b:e] = np.tensordot(w / w.sum(), R[:, b:e], axes=1)
    Xa, ya, Xp = feat[start:b].reshape(-1, M), mat[start:b].reshape(-1), feat[b:e].reshape(-1, M)
    E["stack_logit"][b:e] = LogisticRegression(C=0.05, max_iter=300).fit(Xa, ya).decision_function(Xp).reshape(e - b, 80)
    E["stack_lgb"][b:e] = lgb.LGBMClassifier(n_estimators=60, learning_rate=0.03, num_leaves=7, min_child_samples=400, reg_lambda=20.0,
                                             subsample=0.8, subsample_freq=1, n_jobs=8, verbose=-1, random_state=3).fit(Xa, ya).predict_proba(Xp)[:, 1].reshape(e - b, 80)
ALL = {**{n: R[i] for i, n in enumerate(names)}, **E}
dev, test = np.arange(WARM, H0), np.arange(H0, T)
BAR = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}


def score(s: np.ndarray, idx: np.ndarray) -> dict:
    auc, z = kfeat2.auc_z(kfeat2.auc_per_draw(s, mat, idx))
    out = {"auc": auc, "z": z}
    for k in (3, 4, 5):
        h = kfeat.topk_hits(s, mat, idx, k)
        mu, sd = kfeat.null_stats(k)
        out[f"h{k}"], out[f"z{k}"], out[f"roi{k}"] = float(h.mean()), float((h.mean() - mu) / (sd / np.sqrt(len(idx)))), kfeat.roi(k, h)
    return out


def table(title: str, idx: np.ndarray, rows) -> dict:
    print()
    print("=" * 122)
    print(f"{title}   ({periods[idx[0]]}..{periods[idx[-1]]}, {len(idx)} draws)")
    print("=" * 122)
    print(f"  {'model':<34}{'AUC':>8}{'z':>7} |{'选3':>8}{'z':>7}{'选4':>8}{'z':>7}{'选5':>8}{'z':>7} |{'ROI3':>8}{'ROI4':>8}{'ROI5':>8}")
    out = {}
    for n in rows:
        r = out[n] = score(ALL[n], idx)
        print(f"  {n:<34}{r['auc']:>8.4f}{r['z']:>+7.2f} |" + "".join(f"{r[f'h{k}']:>8.3f}{r[f'z{k}']:>+7.2f}" for k in (3, 4, 5))
              + " |" + "".join(f"{r[f'roi{k}']:>+8.1%}" for k in (3, 4, 5)))
    print(f"  {'-- 无信息 / 打平':<34}{0.5:>8.4f}{'':>7} |{f'0.75/{BAR[3]:.2f}':>15}{f'1.00/{BAR[4]:.2f}':>15}{f'1.25/{BAR[5]:.2f}':>15} |")
    return out


print(f"base models {M} ({sum(n.startswith('lgb') for n in names)} boosted, {sum(n.startswith(('setattn', 'ctxemb', 'seqcnn')) for n in names)} networks, "
      f"{sum(n.startswith(('logit', 'online')) for n in names)} linear, 4 project lines); ensembles {len(E)}")
devr = table("DEVELOPMENT", dev, list(ALL))
zs = np.array([r["z"] for r in devr.values()])
print(f"\n  development AUC z over {len(zs)} candidates: max {zs.max():+.2f}, min {zs.min():+.2f}, sd {zs.std():.2f}  (no information: sd about 1, best of {len(zs)} about +2)")

best_dev = max(devr, key=lambda n: devr[n]["z"])
if REGISTERED.exists():
    reg = json.loads(REGISTERED.read_text(encoding="utf-8"))
    champion = reg["champion"]
    print(f"  registered champion: '{champion}' (registered {reg['registered']}, before draw {reg['first_target']}); development-best today: '{best_dev}'")
    if champion not in ALL:
        raise SystemExit(f"registered champion '{champion}' is not among today's models")
else:
    champion = best_dev
    REGISTERED.write_text(json.dumps({"champion": champion, "registered": dt.date.today().isoformat(), "first_target": target,
                                      "rule": "best development AUC among all base models and ensembles", "dev_auc_z": devr[champion]["z"]},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  REGISTERED champion = '{champion}' (best development AUC, z {devr[champion]['z']:+.2f}); first forward target {target}")

keep = [champion, "adaptive_stage", "behind365"] + [n for n in ("mean_all", "top5_alltime", "top5_trail120", "hedge_3", "stack_logit", "stack_lgb") if n != champion]
keep += sorted((n for n in names if n not in keep), key=lambda n: -devr[n]["z"])[:5] + [n for n in names if n.startswith("项目:") and n not in keep]
testr = table("SEALED TEST — 2026, never used for any choice", test, list(dict.fromkeys(keep)))
allt = {n: score(ALL[n], test) for n in ALL}
c = allt[champion]
se5 = kfeat.null_stats(5)[1] / np.sqrt(len(test))
print(f"\n  champion '{champion}' in 2026: AUC {c['auc']:.4f} (z {c['z']:+.2f}); 选5 {c['h5']:.3f} — break-even {BAR[5]:.3f} is {(BAR[5] - c['h5']) / se5:.1f} standard errors away")
print(f"  do development rankings carry over?  corr(development AUC z, 2026 AUC z) over {len(ALL)} candidates: {np.corrcoef([devr[n]['z'] for n in ALL], [allt[n]['z'] for n in ALL])[0, 1]:+.2f}")
zt = np.array([allt[n]["z"] for n in ALL])
print(f"  2026 AUC z over all candidates: max {zt.max():+.2f}, min {zt.min():+.2f}, mean {zt.mean():+.2f}, sd {zt.std():.2f}")

# ---------------------------------------------------------------- money, 2026
print("\n  2026 in money for the champion's numbers (current prize table, one bet per draw):")
order = np.argsort(-(ALL[champion][test] + np.random.default_rng(0).random((len(test), 80)) * 1e-9), axis=1)
for label, k, n_cover in (("选3 单注", 3, 3), ("选4 单注", 4, 4), ("选5 单注", 5, 5), ("选5 六码复式", 5, 6)):
    hits = np.take_along_axis(mat[test], order[:, :n_cover], axis=1).sum(1).astype(int)
    pay = np.array([sum(comb(h, j) * comb(n_cover - h, k - j) * kfeat.PRIZE[k].get(j, 0) for j in range(k + 1) if k - j <= n_cover - h) for h in hits])
    cost = 2 * comb(n_cover, k)
    print(f"    {label:<12} 投入 {cost * len(test):>5}  返还 {pay.sum():>6.0f}  净 {pay.sum() - cost * len(test):>+7.0f}  ({pay.sum() / (cost * len(test)) - 1:+.1%})   全中 {int((hits >= k).sum()) if n_cover == k else int((hits >= 5).sum())} 次")

# ---------------------------------------------------------------- next draw + ledger
TRACKS = {"champion": champion, "adaptive": "adaptive_stage", "behind365": "behind365"}
entries = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()] if LEDGER.exists() else []
for e in entries:
    e.setdefault("track", "champion")
for track, model in TRACKS.items():
    if not any(e["target"] == target and e["track"] == track for e in entries):
        top = np.argsort(-ALL[model][T], kind="stable")[:10] + 1
        entries.append({"target": target, "track": track, "model": model, "written": dt.datetime.now().isoformat(timespec="seconds"),
                        "top10": [int(v) for v in top]})
LEDGER.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
drawn = {p: set(np.flatnonzero(mat[i]) + 1) for i, p in enumerate(periods)}
print()
print("=" * 122)
print(f"FORWARD LEDGER ({LEDGER.name}) — picks written before each draw")
print("=" * 122)
print(f"  adaptive track = mean of {len(ADAPTIVE)} stage-adaptive models: {', '.join(ADAPTIVE)}")
for track in TRACKS:
    mine = [e for e in entries if e["track"] == track]
    settled = [e for e in mine if e["target"] in drawn]
    for e in mine[-6:]:
        hit = {k: len(set(e["top10"][:k]) & drawn[e["target"]]) for k in (3, 4, 5)} if e["target"] in drawn else None
        print(f"  {track:<9} {e['target']}  {' '.join(f'{v:02d}' for v in e['top10'][:5])} | {' '.join(f'{v:02d}' for v in e['top10'][5:])}   "
              + (f"选3 中{hit[3]} 选4 中{hit[4]} 选5 中{hit[5]}" if hit else "待开奖"))
    if settled:
        h5 = np.array([len(set(e["top10"][:5]) & drawn[e["target"]]) for e in settled])
        print(f"  {track:<9} settled {len(settled)} draws: 选5 mean hits {h5.mean():.3f} (no information 1.25, break-even {BAR[5]:.2f}); "
              f"z {(h5.mean() - 1.25) / (kfeat.null_stats(5)[1] / np.sqrt(len(h5))):+.2f}")
for track, model in TRACKS.items():
    nxt = next(e["top10"] for e in entries if e["target"] == target and e["track"] == track)
    print(f"\n  next draw {target} — {track} '{model}':")
    print(f"    选3  {' '.join(f'{v:02d}' for v in sorted(nxt[:3]))}      选4  {' '.join(f'{v:02d}' for v in sorted(nxt[:4]))}      选5  {' '.join(f'{v:02d}' for v in sorted(nxt[:5]))}"
          f"      六码  {' '.join(f'{v:02d}' for v in sorted(nxt[:6]))}")
