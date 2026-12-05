"""Diagnose the signal paths behind the home rule; no new selector is promoted."""
from pathlib import Path
import sys,json
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent/'repo'/'co-data-mingpan-refactor-generation-core'
sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import kfeat
from co_data_mingpan.sources import native
from home_experiment import replay_sources,baseline_bank,hits_and_pay

if __name__=='__main__':
    periods,dates,mat,pos,wd=kfeat.load()
    rows=json.loads((REPO/'data'/'predict'/'keno8_predict_data.json').read_text(encoding='utf-8-sig'))
    rows.sort(key=lambda r:int(r['period']))
    raw=native.build_historical(rows,());by={}
    for r in raw:by.setdefault(r.period,{})[r.source]=np.array(r.scores)
    store,F,good=replay_sources(mat,periods)
    picks,C,R,credit=baseline_bank(store,F,good,mat)
    pindex={p:i for i,p in enumerate(periods)}
    ratios=[];overlap=[]
    for p,lines in by.items():
        if p<'2026001' or not {'mingpan_line','data_line'}<=lines.keys():continue
        m,d=lines['mingpan_line'],lines['data_line']
        ratios.append(float(.45*np.std(m)/(.45*np.std(m)+.55*np.std(d)+1e-12)))
        mr=np.array(native.ranked_numbers(native.residual_attention_scores({i+1:float(v) for i,v in enumerate(m)})))-1
        t=pindex[p]
        # Same F/C exclusions; do the two raw-diffusion paths propose the same final slot?
        used=set(F[t,:3]);cc=[]
        for v in C[t]:
            if int(v) not in used:cc.append(int(v));used.add(int(v))
            if len(cc)==2:break
        a=next(int(v) for v in R[t] if int(v) not in used)
        b=next(int(v) for v in mr if int(v) not in used)
        overlap.append(a==b)
    yy=np.flatnonzero(np.array(periods)>='2026001')
    probs=store['fusion_probability'][yy]
    result={'2026_raw_mingpan_std_share_mean':float(np.mean(ratios)),
        '2026_raw_mingpan_std_share_median':float(np.median(ratios)),
        'residual_raw_fusion_vs_mingpan_only_same_final_slot':float(np.mean(overlap)),
        'mean_distinct_fusion_probability_levels':float(np.mean([len(set(np.round(v,10))) for v in probs])),
        'fusion_top3_same_probability_fraction':float(np.mean([len(set(np.round(v[order[:3]],10)))==1 for v,order in zip(probs,F[yy])])),
        'years':{},'label':'scale and overlap diagnosis; raw-score scale share is not calibrated feature importance'}
    for year in ['2023','2024','2025','2026']:
        idx=np.array([i for i,p in enumerate(periods) if i>=820 and p.startswith(year)])
        if not len(idx):continue
        h,pay=hits_and_pay(picks['home321'],mat)
        result['years'][year]={'n':len(idx),'home_hits':float(h[idx].mean()),'home_rtp':float(pay[idx].mean()/12),
            'fusion_slots':float(credit[idx,0].mean()),'cold_slots':float(credit[idx,1].mean()),'residual_slot':float(credit[idx,2].mean())}
    (HERE/'source_trace.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
