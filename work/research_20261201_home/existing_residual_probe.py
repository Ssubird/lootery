from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent/'repo'/'co-data-mingpan-refactor-generation-core'
sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import kfeat
from co_data_mingpan.sources import native,native_bundle
from co_data_mingpan.prediction.user_rule import cold_ranking
from co_data_mingpan.fusion import residual_attention_ml as ram
from home_experiment import take_roles,metric,START


def run(seed=None,threads=2):
    begin=time.time();periods,dates,mat,pos,wd=kfeat.load();T=len(mat)
    assert periods[-1]=='2026317'
    if seed is not None:
        rng=np.random.default_rng(seed);order=np.argsort(rng.random(mat.shape),axis=1)[:,:20]
        mat=np.zeros_like(mat);np.put_along_axis(mat,order,1,axis=1)
    raw=json.loads((REPO/'data'/'predict'/'keno8_predict_data.json').read_text(encoding='utf-8-sig'))
    raw.sort(key=lambda r:int(r['period']));pi={p:i for i,p in enumerate(periods)}
    for r in raw:
        if str(r['period']) in pi and native.row_numbers(r):r['numbers']=(np.flatnonzero(mat[pi[str(r['period'])]])+1).tolist()
    bundle=native_bundle.calibrated_bundle(historical=native.build_historical(raw,()),current=native.build_current(raw,()))
    names=ram.available_source_names(bundle.current,bundle.historical)
    rows=ram.complete_period_rows(bundle.historical,names);matrix=ram.build_training_matrix(rows,names)
    ri={next(iter(r.values())).period:i for i,r in enumerate(rows)}
    source={s.period:s for s in bundle.historical if s.name=='fusion_line'}
    F=np.zeros((T+1,80),int);C=np.zeros_like(F);history=[]
    for t,p in enumerate(periods):
        C[t]=np.array(cold_ranking(history))-1
        if p in source:
            F[t]=np.array(source[p].ranked_numbers)-1;history.append(tuple((np.flatnonzero(mat[t])+1).tolist()))
    F[T]=np.array(next(s for s in bundle.current if s.name=='fusion_line').ranked_numbers)-1
    C[T]=np.array(cold_ranking(history))-1
    picks=np.zeros((T+1,6),int);ram.MODEL_N_JOBS=threads
    for b in range(START,T+1,60):
        prior_count=sum(int(p)<int(periods[b]) for p in ri) if b<T else len(rows)
        model=ram.fit_model(ram.matrix_prefix(matrix,prior_count))
        for t in range(b,min(T+1,b+60)):
            row=rows[ri[periods[t]]] if t<T else ram.row_from_sources(bundle.current,names)
            R=np.array(ram.rank_numbers(model,row,names))-1
            picks[t]=take_roles(F[t],C[t],R)[0]
    dev=np.array([i for i,p in enumerate(periods) if i>=START and p<'2026001'])
    yy=np.array([i for i,p in enumerate(periods) if i>=START and p>='2026001'])
    result={'seed':seed,'seconds':time.time()-begin,'candidate':'existing_extra_trees_R1',
        'metrics':{key:metric(picks,mat,periods,idx) for key,idx in [('development',dev),('2026_exploratory',yy),('recent60_exploratory',yy[-60:])]},
        'label':'original ExtraTrees model, refit every60 earlier draws, supplementary exploratory comparison'}
    if seed is None:
        fresh=ram.fit_model(matrix);row=ram.row_from_sources(bundle.current,names)
        R=np.array(ram.rank_numbers(fresh,row,names))-1
        result['fresh_current_numbers']=(take_roles(F[T],C[T],R)[0]+1).tolist()
        np.savez_compressed(HERE/'residual_ml_predictions.npz',picks=picks,periods=np.array(periods),mat=mat)
        dest=HERE/'residual_ml_real.json'
    else:
        out=HERE/'residual_nulls';out.mkdir(exist_ok=True);dest=out/f'seed_{seed}.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('residual',seed,'seconds',result['seconds'],'2026',result['metrics']['2026_exploratory'],flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--nulls',action='store_true');args=ap.parse_args()
    if not args.nulls:run(threads=4)
    else:
        seeds=[s for s in range(52001,52033) if not (HERE/'residual_nulls'/f'seed_{s}.json').exists()]
        begin=time.time()
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(run,s,2) for s in seeds]
            for n,f in enumerate(as_completed(jobs),1):
                r=f.result();print('done',n,'/',len(seeds),'elapsed',time.time()-begin,flush=True)
