from pathlib import Path
import json
import math
import sys

import numpy as np
from scipy.stats import beta,hypergeom

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'research_20261201'))
from set_math import payout

def fair_phase_profit():
    law=np.zeros(362)
    for h in range(7):law[min(361,int(payout(5,h,covered=6)))]+=hypergeom.pmf(h,80,20,6)
    total=np.array([1.0])
    for _ in range(30):
        v=np.convolve(total,law);total=v[:362]
        if len(v)>362:total[-1]+=v[362:].sum()
    return float(total[-1])


def mc(real,values):
    n=len(values);m=sum(v>=real for v in values)
    ci=[0 if m==0 else float(beta.ppf(.025,m,n-m+1)),1 if m==n else float(beta.ppf(.975,m+1,n-m))]
    return {'statistic':real,'exceedances':m,'nulls':n,'plus_one_p':(m+1)/(n+1),'tail_95_ci':ci,
        'label':'exploratory full-pipeline screening; does not correct all prior sessions'}


def stats(r,selected=False):
    names=[r['development_champion']] if selected else list(r['metrics'])
    cells=[r['metrics'][n]['2026_exploratory'] for n in names]
    p0=fair_phase_profit();p4=float(hypergeom.sf(3,80,20,6))
    return {'max_hits':max(c['hit_z'] for c in cells),
        'max_ge4':max((c['p_ge4']-p4)*math.sqrt(c['n']/(p4*(1-p4))) for c in cells),
        'max_phase_profit':max((c['phase_profit_rate']-p0)*math.sqrt(c['complete_phases']/(p0*(1-p0))) for c in cells),
        'max_RTP':max(c['rtp'] for c in cells)}


if __name__=='__main__':
    real=json.loads((HERE/'real_results.json').read_text(encoding='utf-8'))
    nulls=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((HERE/'nulls').glob('*.json'))]
    assert len(nulls)==32
    assert all((r['data_last'],r['n_draws'])==(real['data_last'],real['n_draws']) for r in nulls)
    result={'full_null_histories':len(nulls),'fair_phase_profit':fair_phase_profit(),'family':{},'paired':{}}
    for key,selected in [('all_declared',False),('development_selected',True)]:
        s=stats(real,selected);ns=[stats(r,selected) for r in nulls]
        result['family'][key]={name:mc(value,[v[name] for v in ns]) for name,value in s.items()}
    z=np.load(HERE/'home_predictions.npz');mat=z['mat'];periods=z['periods']
    idx=np.flatnonzero(periods>='2026001')
    from home_experiment import hits_and_pay
    base_h,base_p=hits_and_pay(z['home321'],mat)
    rng=np.random.default_rng(82131);start=rng.integers(0,len(idx),(5000,math.ceil(len(idx)/30)))
    bi=((start[...,None]+np.arange(30))%len(idx)).reshape(5000,-1)[:,:len(idx)]
    for name in real['metrics']:
        h,p=hits_and_pay(z[name],mat);dh=h[idx]-base_h[idx];dr=(p[idx]-base_p[idx])/12
        result['paired'][name]={'mean_hit_delta':float(dh.mean()),'rtp_delta':float(dr.mean()),
            'hit_delta_95_block_bootstrap':np.quantile(dh[bi].mean(1),[.025,.975]).tolist(),
            'rtp_delta_95_block_bootstrap':np.quantile(dr[bi].mean(1),[.025,.975]).tolist()}
    for key in ['mean_hits','p_ge4','phase_profit_rate','rtp']:
        def delta(r):return r['metrics']['home321']['2026_exploratory'][key]-r['metrics']['fusion6']['2026_exploratory'][key]
        result.setdefault('home_vs_fusion_full_null',{})[key]=mc(delta(real),[delta(r) for r in nulls])
    (HERE/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'family':result['family'],'home_vs_fusion_full_null':result['home_vs_fusion_full_null']},ensure_ascii=False,indent=2))
