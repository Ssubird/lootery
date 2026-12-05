"""Frozen, causal research experiment. Original data, models and ledger stay intact.

Historical returns use the current prize table for every year: a rule-normalized replay,
not a claim about the money actually paid under older rules. No promotion is performed.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import kfeat
from set_math import conditional_set_nll, numpy_log_partition, payout

START = 820
PLAYS = {"pick3": (3, 3), "pick4": (4, 4), "pick5_cover6": (5, 6), "pick10": (10, 10)}
NAMES = ["conditional_set_attention", "same_attention_listwise_control", "cardinality_bayes_switch", "payout_adaptive_hybrid"]
CONFIG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
UNIFORM_NLL = math.lgamma(81) - math.lgamma(21) - math.lgamma(61)


def subset_nll(score, y):
    return numpy_log_partition(score, 20) - (score * y).sum(-1)


class SetNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp = nn.Linear(d, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.2, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        s = self.out(self.attn(self.inp(x))).squeeze(-1)
        return s - s.mean(-1, keepdim=True)


def fit_neural(X, mat, kind, seed, quiet=False):
    """Refit every 60 draws, early stop using 100 earlier draws; keep uniform if preferable."""
    torch.manual_seed(seed)
    T, d = len(mat), X.shape[-1]
    Y = torch.tensor(mat, dtype=torch.float32)
    out = np.full((T + 1, 80), np.nan, dtype=np.float32)
    log = []
    for b in range(START, T + 1, CONFIG["neural_block"]):
        end = min(T + 1, b + CONFIG["neural_block"])
        split = b - CONFIG["neural_validation_window"]
        lo = max(200, split - CONFIG["neural_train_window"])
        ref = X[lo:split].reshape(-1, d)
        Z = torch.tensor(np.clip((X[lo:end] - ref.mean(0)) / (ref.std(0) + 1e-5), -8, 8), dtype=torch.float32)
        model = SetNet(d)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
        best = UNIFORM_NLL
        state = copy.deepcopy(model.state_dict())
        bad = kept = 0
        train = torch.arange(split - lo)
        for ep in range(CONFIG["neural_max_epochs"]):
            model.train()
            perm = train[torch.randperm(len(train))]
            for a in range(0, len(perm), 64):
                idx = perm[a:a + 64]
                s = model(Z[idx])
                yy = Y[lo + idx]
                loss = conditional_set_nll(s, yy, 20) / 20 if kind == "set" else -(torch.log_softmax(s, 1) * yy).sum(1).mean() / 20
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                s = model(Z[split-lo:b-lo])
                v = float(conditional_set_nll(s, Y[split:b], 20))
            if v < best - 1e-4:
                best, state, kept, bad = v, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= 2:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            out[b:end] = model(Z[b-lo:end-lo]).numpy()
        log.append({"begin": b, "end": end, "epochs_kept": kept, "validation_nll_delta": best-UNIFORM_NLL})
        if not quiet and (len(log) % 5 == 0 or end == T + 1):
            print(f"{kind} blocks={len(log)} row={b} epochs={kept} val_delta={best-UNIFORM_NLL:+.4f}", flush=True)
    return out, log


def frequency_bank(mat):
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    t = np.arange(T + 1)
    out, names = [], []
    prior = CONFIG["beta_prior_strength"]
    for L in CONFIG["frequency_windows"]:
        lo = np.maximum(0, t-L)
        p = (cs[t]-cs[lo]+prior*0.25) / (t-lo+prior)[:, None]
        logit = np.log(p/(1-p))
        logit -= logit.mean(-1, keepdims=True)
        for sign in (1, -1):
            out.append(sign*logit)
            names.append(f"freq{L}_{'hot' if sign == 1 else 'cold'}")
    return np.stack(out), names


def bayes_switch(mat):
    bank, names = frequency_bank(mat)
    T, E = len(mat), len(bank)
    losses = subset_nll(bank[:, :T], mat[None])
    w = np.full(E, 1/E)
    score = np.zeros((T+1, 80))
    hazard = CONFIG["bayes_switch_hazard"]
    for t in range(T+1):
        score[t] = w @ bank[:, t]
        if t < T:
            ww = w * np.exp(-(losses[:, t]-losses[:, t].min()))
            w = (1-hazard)*ww/ww.sum()+hazard/E
    return score, {"names": names, "weights_next": w.tolist()}


def tickets(score, cover, tie):
    # Fixed random tie breaker generated independently of draw labels.
    return np.argsort(-(score+tie), axis=-1, kind="stable")[..., :cover]


def payout_array(score, mat, play, tie):
    k, c = PLAYS[play]
    idx = tickets(score[:len(mat)], c, tie[:len(mat)])
    hits = np.take_along_axis(mat, idx, axis=-1).sum(-1).astype(int)
    pay = np.array([payout(k, int(h), covered=c) for h in hits], dtype=float)
    return hits, pay


def adaptive_hybrid(base, mat, play, tie):
    """Update after a draw using its actual wheel payout, separately for each play."""
    T = len(mat)
    B = np.stack([np.zeros_like(base[0])] + base)
    E = len(B)
    B[:, :START] = 0
    returns = np.stack([payout_array(s, mat, play, tie)[1] for s in B])
    k, c = PLAYS[play]
    cost = 2*math.comb(c,k)
    # Bounded log return keeps one 1000-yuan hit from setting the entire regime.
    gain = np.log1p(returns/cost)
    gain = np.minimum(gain, 3.0)
    w = np.full(E,1/E)
    out = np.zeros_like(base[0])
    for t in range(START,T+1):
        out[t] = w @ B[:,t]
        if t<T:
            ww = w*np.exp(CONFIG["payout_meta_eta"]*(gain[:,t]-gain[:,t].max()))
            w = (1-1/60)*ww/ww.sum()+(1/60)/E
    return out, w.tolist()


def e_process(score, mat, start):
    """Mixture of fixed-start likelihood-ratio martingales; sum of start priors is one.

    Computed only as a retrospective diagnostic here; historical protocol selection
    prevents calling the resulting values fresh prospective evidence.
    """
    llr = UNIFORM_NLL-subset_nll(score[start:len(mat)],mat[start:])
    log_invested, log_maximum, log_current = -np.inf, 0.0, 0.0
    for i,g in enumerate(llr):
        log_prior = -math.log(i+1)-math.log(i+2)
        log_invested = float(np.logaddexp(log_invested,log_prior))+float(g)
        log_current = float(np.logaddexp(log_invested,-math.log(i+2)))
        log_maximum = max(log_maximum,log_current)
    return {"final":math.exp(log_current) if log_current<700 else None,
            "maximum":math.exp(log_maximum) if log_maximum<700 else None,
            "log_final":log_current,"log_maximum":log_maximum,
            "llr_sum":float(llr.sum()),"label":"retrospective diagnostic"}


def metric(score, mat, periods, idx, play, tie):
    k,c = PLAYS[play]
    cost=2*math.comb(c,k)
    h,pay=payout_array(score,mat,play,tie)
    h,pay=h[idx],pay[idx]
    if not len(h): return {}
    whole=len(h)//30
    phase=pay[:whole*30].reshape(whole,30).sum(1)-30*cost if whole else np.array([])
    sd=math.sqrt(c*0.25*0.75*(80-c)/79)
    return {"n":len(h),"mean_hits":float(h.mean()),"hit_z":float((h.mean()-c/4)*math.sqrt(len(h))/sd),
            "rtp":float(pay.sum()/(cost*len(h))),"return_without_largest":float((pay.sum()-pay.max())/(cost*len(h))),
            "cost":float(cost*len(h)),"payout":float(pay.sum()),"largest_payout":float(pay.max()),
            "hit_histogram":np.bincount(h,minlength=c+1).tolist(),"complete_phases":whole,
            "phase_profit_rate":float((phase>0).mean()) if whole else None,
            "phase_median_net":float(np.median(phase)) if whole else None,
            "proper_nll_delta":float((subset_nll(score[idx],mat[idx])-UNIFORM_NLL).mean()),
            "window_first":periods[idx[0]],"window_last":periods[idx[-1]]}


def pipeline(mat, pos, wd, periods, seed, quiet=False):
    X,_=kfeat.build(mat,pos,wd)
    T=len(mat)
    tie=np.random.default_rng(18001).random((T+1,80))*1e-9
    s1,log1=fit_neural(X,mat,"set",CONFIG["neural_seeds"][0],quiet)
    s2,log2=fit_neural(X,mat,"listwise",CONFIG["neural_seeds"][0],quiet)
    bs,weights=bayes_switch(mat)
    base=[np.nan_to_num(s1),np.nan_to_num(s2),bs]
    outputs={p:dict(zip(NAMES[:3],base)) for p in PLAYS}
    meta={}
    for p in PLAYS:
        outputs[p][NAMES[-1]],meta[p]=adaptive_hybrid(base,mat,p,tie)
    return outputs,{"neural_set":log1,"neural_control":log2,"bayes":weights,"hybrid_weights":meta},tie


def run(seed=None, threads=4):
    torch.set_num_threads(threads)
    begin=time.time()
    periods,dates,mat,pos,wd=kfeat.load()
    if periods[-1] != CONFIG["data_cutoff"]:
        raise ValueError(f"Frozen experiment requires {CONFIG['data_cutoff']}; found {periods[-1]}. Use shadow_update.py for new observations.")
    if seed is not None:
        rng=np.random.default_rng(seed)
        order=np.argsort(rng.random(mat.shape),axis=1)[:,:20]
        mat=np.zeros_like(mat);pos=np.zeros_like(pos)
        np.put_along_axis(mat,order,1,axis=1)
        np.put_along_axis(pos,order,np.broadcast_to(np.arange(1,21),(len(mat),20)),axis=1)
    outputs,fitlog,tie=pipeline(mat,pos,wd,periods,seed,quiet=seed is not None)
    i26=np.array([i for i,p in enumerate(periods) if p>="2026001"])
    dev=np.array([i for i,p in enumerate(periods) if i>=START and p<"2026001"])
    segments={"development":dev,"2026_exploratory":i26,"recent60_exploratory":i26[-60:]}
    metrics={}
    for p in PLAYS:
        metrics[p]={}
        for name,s in outputs[p].items():
            metrics[p][name]={key:metric(s,mat,periods,idx,p,tie) for key,idx in segments.items()}
    selected={p:max(NAMES,key=lambda n:(metrics[p][n]["development"]["phase_profit_rate"],metrics[p][n]["development"]["rtp"])) for p in PLAYS}
    # Full declared search family; same selection and max-statistic on every null history.
    maxz=max(metrics[p][n]["2026_exploratory"]["hit_z"] for p in PLAYS for n in NAMES)
    selectedz=max(metrics[p][selected[p]]["2026_exploratory"]["hit_z"] for p in PLAYS)
    result={"seed":seed,"seconds":time.time()-begin,"data_last":periods[-1],"n_draws":len(mat),
            "metrics":metrics,"development_champions":selected,"max_hit_z":maxz,"selected_max_hit_z":selectedz,"fit":fitlog}
    if seed is None:
        # Simple, known reversion baseline. All comparisons share the same tie-breaking.
        bank,_=frequency_bank(mat)
        behind=-bank[10]  # 365-draw hot bank -> cold; monotonic prior shrink preserves ranking.
        result["baselines"]={p:{key:metric(behind,mat,periods,idx,p,tie) for key,idx in segments.items()} for p in PLAYS}
        result["e_process"]={p:e_process(outputs[p][selected[p]],mat,i26[0]) for p in PLAYS}
        payload={f"{p}__{n}":s for p in PLAYS for n,s in outputs[p].items()}
        payload.update(periods=np.array(periods),mat=mat,tie=tie)
        np.savez_compressed(HERE/"real_predictions.npz",**payload)
        (HERE/"real_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({k:result[k] for k in ("seconds","data_last","development_champions","max_hit_z","selected_max_hit_z")},ensure_ascii=False),flush=True)
    else:
        dest=HERE/"nulls";dest.mkdir(exist_ok=True)
        (dest/f"seed_{seed}.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
        print(f"null {seed}: maxz={maxz:.3f} selectedz={selectedz:.3f} seconds={result['seconds']:.1f}",flush=True)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--null-seed",type=int)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    run(args.null_seed,args.threads)
