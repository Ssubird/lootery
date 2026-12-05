"""Additional diagnostics are explicitly post hoc. Include the supplementary
existing-model arm in the same paired null worlds before making a family comparison.
"""
from pathlib import Path
import json
from copy import deepcopy
import math
import numpy as np

from summarize import stats,mc

HERE=Path(__file__).resolve().parent

def combine(r,extra):
    out=deepcopy(r);out['metrics']['existing_extra_trees_R1']=extra['metrics']
    out['development_champion']=max(out['metrics'],key=lambda n:(out['metrics'][n]['development']['phase_profit_rate'],out['metrics'][n]['development']['rtp']))
    return out

def full_stat(r):
    cells=[]
    for name,m in r['metrics'].items():
        a,b=m['development'],m['2026_exploratory'];n=a['n']+b['n']
        cells.append({'rtp':(a['rtp']*a['n']+b['rtp']*b['n'])/n,'hit6':a['histogram'][6]+b['histogram'][6]})
    return {'max_full_window_rtp':max(c['rtp'] for c in cells),'max_full_window_hit6':max(c['hit6'] for c in cells)}

if __name__=='__main__':
    base=json.loads((HERE/'real_results.json').read_text(encoding='utf-8'))
    extra=json.loads((HERE/'residual_ml_real.json').read_text(encoding='utf-8'))
    real=combine(base,extra);nulls=[]
    for seed in range(52001,52033):
        r=json.loads((HERE/'nulls'/f'seed_{seed}.json').read_text(encoding='utf-8'))
        ex=json.loads((HERE/'residual_nulls'/f'seed_{seed}.json').read_text(encoding='utf-8'))
        nulls.append(combine(r,ex))
    result={'evidence_label':'supplementary exploratory family, expanded after first results; full-window diagnostics are post hoc',
        'null_histories':32,'expanded_development_champion':real['development_champion'],'family':{},'posthoc_full_window':{}}
    for label,selected in [('all_12_candidates',False),('development_selected',True)]:
        s=stats(real,selected);ns=[stats(r,selected) for r in nulls]
        result['family'][label]={k:mc(v,[n[k] for n in ns]) for k,v in s.items()}
    s=full_stat(real);ns=[full_stat(r) for r in nulls]
    result['posthoc_full_window']={k:mc(v,[n[k] for n in ns]) for k,v in s.items()}
    z=np.load(HERE/'home_predictions.npz');zz=np.load(HERE/'residual_ml_predictions.npz')
    mat=z['mat'];idx=np.flatnonzero(z['periods']>='2026001')
    from home_experiment import hits_and_pay
    h0,p0=hits_and_pay(z['home321'],mat);h,p=hits_and_pay(zz['picks'],mat)
    rng=np.random.default_rng(20213);st=rng.integers(0,len(idx),(5000,math.ceil(len(idx)/30)))
    bi=((st[...,None]+np.arange(30))%len(idx)).reshape(5000,-1)[:,:len(idx)]
    dh=h[idx]-h0[idx];dr=(p[idx]-p0[idx])/12
    result['residual_ml_minus_home']={'hit_delta':float(dh.mean()),'rtp_delta':float(dr.mean()),
        'hit_delta_95_ci':np.quantile(dh[bi].mean(1),[.025,.975]).tolist(),'rtp_delta_95_ci':np.quantile(dr[bi].mean(1),[.025,.975]).tolist()}
    (HERE/'extended_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
