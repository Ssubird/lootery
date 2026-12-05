"""Crowding forecasts and monthly holds with thresholds formed at the decision time.

This predicts ticket-holder crowding, not winning numbers. 2025/2026 results are
retrospective comparisons and do not establish realized monthly profitability.
"""
from pathlib import Path
import json
import math
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import ssqcrowd as sc


def score(model,X):
    kind,obj,mu,sd=model
    Z=np.clip((X-mu)/sd,-10,10)
    return sc.predict(obj,X) if kind=="ridge" else np.log(np.maximum(obj.predict(Z),1e-12))


def train(kind,X,count,exposure,param):
    mu,sd=X.mean(0),X.std(0)+1e-6
    if kind=="ridge":
        obj=sc.fit(X,np.log((count+0.5)/exposure),param)
    else:
        Z=np.clip((X-mu)/sd,-10,10)
        if kind=="poisson":
            obj=PoissonRegressor(alpha=param,max_iter=300)
        else:
            obj=HistGradientBoostingRegressor(loss="poisson",max_iter=80,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=param,random_state=101)
        obj.fit(Z,count/exposure,sample_weight=exposure/exposure.mean())
    return kind,obj,mu,sd


if __name__=="__main__":
    hist=sc.History()
    X,count,exposure,per,idx=[],[],[],[],[]
    for t,r in enumerate(hist.rows):
        if r["period"]>="2014001" and r["sales"]>0:
            X.append(sc.features(np.array([r["reds"]]),hist.state(t))[0])
            count.append(r["tiers"][1][0])
            exposure.append((r["sales"]/2)/sc.RED_COMBOS*15/16)
            per.append(r["period"]);idx.append(t)
    X,count,exposure,per,idx=map(np.array,(X,count,exposure,per,idx))
    tr=np.flatnonzero(per<"2025001")
    cut=int(len(tr)*0.8)
    fitidx,validx=tr[:cut],tr[cut:]
    grids={"ridge":[1,30,300],"poisson":[0.003,0.03,0.3],"poisson_tree":[1,10,100]}
    models,result={},{}
    y=np.log((count+0.5)/exposure)
    for kind,grid in grids.items():
        trials=[]
        for param in grid:
            model=train(kind,X[fitidx],count[fitidx],exposure[fitidx],param)
            pp=score(model,X[validx]);rate=np.exp(pp)
            # Poisson objective including sales exposure; only earlier validation picks parameters.
            nll=float(np.mean(exposure[validx]*rate-count[validx]*np.log(rate)))
            trials.append((nll,param))
        chosen=min(trials)[1]
        model=train(kind,X[tr],count[tr],exposure[tr],chosen)
        models[kind]=model
        pp=score(model,X)
        result[kind]={"parameter":chosen,"validation_objective":min(trials)[0],"years":{},"hold":{}}
        for year in ("2025","2026"):
            sel=np.flatnonzero(np.char.startswith(per,year))
            result[kind]["years"][year]={"n":len(sel),"spearman":float(spearmanr(pp[sel],y[sel]).statistic),
                "log_rmse":float(np.sqrt(np.mean((pp[sel]-y[sel])**2)))}
        # First draw of each month; decision uses the candidates and state then available.
        starts=[];months=set()
        for t,r in enumerate(hist.rows):
            if r["period"]<"2025001" or t+12>=len(hist.rows):continue
            month=r["date"][:7]
            if month not in months:months.add(month);starts.append(t)
        curves=[];ratios=[]
        for t in starts:
            rng=np.random.default_rng(61000+t)
            cand=np.sort(np.array([rng.choice(33,6,replace=False)+1 for _ in range(3000)]),axis=1)
            pp0=score(model,sc.features(cand,hist.state(t)))
            # A bounded low-crowding band of the CURRENT candidate set, not future predictions.
            low,high=np.quantile(pp0,[0.03,0.10])
            held=cand[(pp0>=low)&(pp0<=high)][:40]
            curve=[float(np.exp(score(model,sc.features(held,hist.state(t+j)))).mean()) for j in range(13)]
            curves.append(curve)
            ratios.append(curve[0]/float(np.exp(pp0).mean()))
        curves=np.array(curves)
        result[kind]["hold"]={"months":len(starts),"predicted_crowding_curve":curves.mean(0).tolist(),
            "monthly_drift":float(curves.mean()/curves[:,0].mean()-1),"start_vs_random_candidate_ratio":float(np.mean(ratios)),
            "label":"model-predicted crowding, not realized payout or number accuracy"}
    result["data_last"]=hist.rows[-1]["period"]
    result["evidence_label"]="retrospective 2025/2026 comparison; current candidate band is causal"
    (HERE/"ssq_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    for kind in grids:print(kind,json.dumps(result[kind],ensure_ascii=False),flush=True)
