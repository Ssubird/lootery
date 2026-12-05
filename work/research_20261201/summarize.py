"""Compare the entire declared family against complete retraining under the null."""
from pathlib import Path
import json
import math
import sys

import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import hyper_pmf
from set_math import payout
from hybrid_experiment import PLAYS,NAMES


def fair_phase_profit(play):
    """Exact convolution, with payouts beyond the strict-profit threshold absorbed."""
    k,c=PLAYS[play]
    cost=2*math.comb(c,k)
    cap=30*cost+1
    law=np.zeros(cap+1)
    for h,p in enumerate(hyper_pmf(c)):
        law[min(cap,int(payout(k,h,covered=c)))]+=p
    total=np.array([1.0])
    for _ in range(30):
        out=np.convolve(total,law)
        total=out[:cap+1]
        if len(out)>cap+1:total[-1]+=out[cap+1:].sum()
    return float(total[-1])


def family_stats(result,selected=False):
    phase_z=[];hit_z=[];rates=[]
    for p in PLAYS:
        p0=fair_phase_profit(p)
        chosen=[result['development_champions'][p]] if selected else NAMES
        for n in chosen:
            m=result['metrics'][p][n]['2026_exploratory']
            hit_z.append(m['hit_z']);rates.append(m['rtp'])
            phase_z.append((m['phase_profit_rate']-p0)/math.sqrt(p0*(1-p0)/m['complete_phases']))
    return {'max_hits':max(hit_z),'max_phase_profit':max(phase_z),'max_RTP':max(rates)}


def monte_carlo(real,values):
    m=sum(v>=real for v in values);N=len(values)
    lo=0 if m==0 else float(beta.ppf(0.025,m,N-m+1))
    hi=1 if m==N else float(beta.ppf(0.975,m+1,N-m))
    return {'statistic':real,'null_exceedances':m,'null_histories':N,'corrected_p':(m+1)/(N+1),
            'null_tail_probability_95_interval':[lo,hi],
            'interpretation':'family-wise screening; historical design remains exploratory'}


def paired_bootstrap(predictions,mat,baseline,play,idx):
    from hybrid_experiment import payout_array
    tie=predictions['tie']
    h,pay=payout_array(predictions[f'{play}__{baseline}'],mat,play,tie)
    # Baseline scores are stored separately by the reporting code below.
    return h,pay


if __name__=='__main__':
    real=json.loads((HERE/'real_results.json').read_text(encoding='utf-8'))
    nulls=[json.loads(f.read_text(encoding='utf-8')) for f in sorted((HERE/'nulls').glob('seed_*.json'))]
    for r in nulls:
        if (r['n_draws'],r['data_last'])!=(real['n_draws'],real['data_last']):
            raise ValueError('Null and real data lengths differ')
    result={'nulls_complete':len(nulls),'fair_phase_profit':{p:fair_phase_profit(p) for p in PLAYS},'family_tests':{}}
    for label,selected in [('all_declared_candidates',False),('development_selected_champions',True)]:
        stat=family_stats(real,selected)
        ns=[family_stats(r,selected) for r in nulls]
        result['family_tests'][label]={k:monte_carlo(v,[s[k] for s in ns]) for k,v in stat.items()}
    (HERE/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
