"""External comparison with the original AutoStage. Its old models are not part of
the new controlled null family; this file never calls that comparison null-validated.
"""
from pathlib import Path
import json
import sys
import math
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import kfeat2
import autostage
from hybrid_experiment import PLAYS,payout_array


if __name__=='__main__':
    D=kfeat2.load()
    X,names,_,_=kfeat2.build(D)
    _,R=autostage.bank(X,names,D['mat'],extra=autostage.load_base_preds(D))
    old,_=autostage.run(R,D['mat'])
    pred=np.load(HERE/'real_predictions.npz')
    i=np.flatnonzero(np.array(D['periods'])>='2026001')
    tie=pred['tie'];mat=D['mat']
    rng=np.random.default_rng(62001)
    starts=rng.integers(0,len(i),(5000,math.ceil(len(i)/30)))
    bootidx=((starts[...,None]+np.arange(30))%len(i)).reshape(5000,-1)[:,:len(i)]
    result={}
    for p,(k,c) in PLAYS.items():
        obj={3:'h3',4:'h4',6:'h6',10:'h10'}[c]
        h0,p0=payout_array(old[obj],mat,p,tie)
        h1,p1=payout_array(pred[f'{p}__cardinality_bayes_switch'],mat,p,tie)
        dh=h1[i]-h0[i];dr=(p1[i]-p0[i])/(2*math.comb(c,k))
        result[p]={'original_autostage_mean_hits':float(h0[i].mean()),'original_autostage_rtp':float(p0[i].mean()/(2*math.comb(c,k))),
            'bayes_minus_original_hit_mean':float(dh.mean()),'bayes_minus_original_rtp':float(dr.mean()),
            'paired_30_draw_block_bootstrap_hits_95_ci':np.quantile(dh[bootidx].mean(1),[0.025,0.975]).tolist(),
            'paired_30_draw_block_bootstrap_rtp_95_ci':np.quantile(dr[bootidx].mean(1),[0.025,0.975]).tolist(),
            'label':'exploratory paired comparison; original AutoStage not included in new complete-null family'}
    (HERE/'original_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
