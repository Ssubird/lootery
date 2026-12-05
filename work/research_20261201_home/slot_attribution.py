"""Exact uniform-fill controls hold the other home slots fixed. This is an audit,
not an outcome-dependent forecasting feature or a claim about future returns.
"""
from pathlib import Path
import sys,json,math
import numpy as np
from scipy.stats import hypergeom

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from home_experiment import replay_sources,baseline_bank
import kfeat
from set_math import payout

if __name__=='__main__':
    periods,dates,mat,pos,wd=kfeat.load();store,F,good=replay_sources(mat,periods)
    picks,C,R,credit=baseline_bank(store,F,good,mat);idx=np.flatnonzero(np.array(periods)>='2026001')
    rng=np.random.default_rng(63131);st=rng.integers(0,len(idx),(5000,math.ceil(len(idx)/30)))
    bi=((st[...,None]+np.arange(30))%len(idx)).reshape(5000,-1)[:,:len(idx)]
    result={};real_h=np.take_along_axis(mat,picks['home321'][:len(mat)],axis=1).sum(1).astype(int)
    real_p=np.asarray(payout(5,real_h,covered=6))
    for role,j,quota,other in [('fusion',0,3,3),('cold',1,2,4),('residual',2,1,5)]:
        actual=credit[:,j];fixed=credit.sum(1)-actual;expect=quota*(20-fixed)/(80-other)
        d=actual[idx]-expect[idx];ep=np.zeros(len(mat));e4=np.zeros(len(mat))
        for h in range(quota+1):
            mass=hypergeom.pmf(h,80-other,20-fixed,quota)
            ep+=mass*np.asarray(payout(5,fixed.astype(int)+h,covered=6));e4+=mass*(fixed+h>=4)
        dp=(real_p[idx]-ep[idx])/12
        result[role]={'slots':quota,'actual_slot_hits':float(actual[idx].mean()),'exact_random_fill_expected_hits':float(expect[idx].mean()),
            'hit_delta':float(d.mean()),'hit_delta_95_block_bootstrap':np.quantile(d[bi].mean(1),[.025,.975]).tolist(),
            'home_RTP':float(real_p[idx].mean()/12),'exact_random_fill_RTP':float(ep[idx].mean()/12),
            'rtp_delta_95_block_bootstrap':np.quantile(dp[bi].mean(1),[.025,.975]).tolist(),
            'home_p_ge4':float((real_h[idx]>=4).mean()),'exact_random_fill_p_ge4':float(e4[idx].mean()),
            'label':'random fills averaged exactly conditional on the other frozen slots; not a future forecast'}
    (HERE/'exact_slot_attribution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
