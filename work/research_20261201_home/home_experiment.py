"""Rebuild and study the actual home-page 3/2/1 wheel, without changing production.

Every simulated history rebuilds the original native scores AND isotonic calibration.
The learnt candidates retain exactly three fusion, two cold, one residual assignments.
"""
from __future__ import annotations
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent/'repo'/'co-data-mingpan-refactor-generation-core'
sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'research_20261201'))
import kfeat
from co_data_mingpan.sources import native,native_bundle
from co_data_mingpan.prediction.user_rule import cold_ranking,select_user_rule
from set_math import payout

CFG=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
START=CFG['model_start']
NAMES=CFG['candidate_names']


def ranking(v):
    return np.lexsort((np.arange(80),-np.round(v,12)))


def replay_sources(mat,periods):
    rows=json.loads((REPO/'data'/'predict'/'keno8_predict_data.json').read_text(encoding='utf-8-sig'))
    rows.sort(key=lambda r:int(r['period']))
    byp={p:i for i,p in enumerate(periods)}
    # Preserve the original missing-number rows; native model warm-up remains identical.
    for r in rows:
        if str(r['period']) in byp and native.row_numbers(r):
            r['numbers']=(np.flatnonzero(mat[byp[str(r['period'])]])+1).tolist()
    lines=native.build_historical(rows,())
    cur=native.build_current(rows,())
    bundle=native_bundle.calibrated_bundle(historical=lines,current=cur)
    T=len(mat);store={name:np.zeros((T+1,80)) for name in ['fusion_raw','fusion_probability','fusion_uncertainty','residual_probability','mingpan_probability','data_probability']}
    orders=np.broadcast_to(np.arange(80),(T+1,80)).copy();good=np.zeros(T+1,bool)
    for s in (*bundle.historical,*bundle.current):
        t=byp.get(s.period,T)
        if s.name=='fusion_line':
            good[t]=True;orders[t]=np.array(s.ranked_numbers)-1
            store['fusion_raw'][t]=s.surface.raw_scores if s.surface else native_bundle.ranked_scores(s.ranked_numbers)
            if s.surface:
                store['fusion_probability'][t]=s.surface.probabilities;store['fusion_uncertainty'][t]=s.surface.uncertainty
        if s.name in ['mingpan_line','data_line','residual_attention_reference'] and s.surface:
            key={'mingpan_line':'mingpan_probability','data_line':'data_probability','residual_attention_reference':'residual_probability'}[s.name]
            store[key][t]=s.surface.probabilities
    return store,orders,good


def take_roles(F,C,R,quota=(3,2,1)):
    used=set();out=[];roles=[]
    for order,n in zip((F,C,R),quota):
        chosen=[]
        if n==0:
            roles.append(chosen)
            continue
        for v in order:
            if int(v) not in used:
                chosen.append(int(v));used.add(int(v))
                if len(chosen)==n:break
        out.extend(chosen);roles.append(chosen)
    return np.array(out,dtype=int),roles


def baseline_bank(store,F,good,mat):
    T=len(mat);C=np.zeros_like(F);R=np.zeros_like(F);RP=np.zeros_like(F)
    chosen={n:np.zeros((T+1,6),int) for n in NAMES[:8]}
    credit=np.zeros((T,3));history=[];cs=np.vstack([np.zeros((1,80)),np.cumsum(mat,axis=0)])
    rng=np.random.default_rng(12133)
    for t in range(T+1):
        C[t]=np.array(cold_ranking(history))-1
        raw={i+1:float(v) for i,v in enumerate(store['fusion_raw'][t])}
        prob={i+1:float(v) for i,v in enumerate(store['fusion_probability'][t])}
        R[t]=np.array(native.ranked_numbers(native.residual_attention_scores(raw)))-1
        RP[t]=np.array(native.ranked_numbers(native.residual_attention_scores(prob)))-1
        base,roles=take_roles(F[t],C[t],R[t]);chosen['home321'][t]=base
        chosen['fusion6'][t]=F[t,:6]
        chosen['no_cold_501'][t]=take_roles(F[t],C[t],R[t],(5,0,1))[0]
        chosen['no_residual_420'][t]=take_roles(F[t],C[t],R[t],(4,2,0))[0]
        available=np.array(sorted(set(range(80))-set(roles[0]+roles[2])))
        chosen['cold_placebo321'][t]=roles[0]+rng.choice(available,2,replace=False).tolist()+roles[2]
        available=np.array(sorted(set(range(80))-set(roles[0]+roles[1])))
        chosen['residual_placebo321'][t]=roles[0]+roles[1]+[int(rng.choice(available))]
        chosen['probability_residual321'][t]=take_roles(F[t],C[t],RP[t])[0]
        cold365=ranking(-(cs[t]-cs[max(0,t-365)]))
        chosen['cold365_321'][t]=take_roles(F[t],cold365,R[t])[0]
        if t<T:
            credit[t]=[sum(mat[t,v] for v in role) for role in roles]
            if good[t]:history.append(tuple((np.flatnonzero(mat[t])+1).tolist()))
    return chosen,C,R,credit


def learned_scores(X,mat,threads):
    T,d=len(mat),X.shape[-1]
    linear=np.zeros((T+1,80));tree=np.zeros_like(linear)
    for b in range(START,T+1,CFG['refit_block']):
        lo=max(350,b-CFG['training_window']);end=min(T+1,b+CFG['refit_block'])
        a=X[lo:b].reshape(-1,d);p=X[b:end].reshape(-1,d)
        mu,sd=a.mean(0),a.std(0)+1e-6
        aa=np.clip((a-mu)/sd,-8,8);pp=np.clip((p-mu)/sd,-8,8);y=mat[lo:b].reshape(-1)
        w=np.linalg.solve(aa.T@aa+CFG['linear_ridge_strength']*len(aa)*np.eye(d),aa.T@(y-0.25))
        linear[b:end]=(pp@w).reshape(-1,80)
        params={k:v for k,v in CFG['tree'].items() if k!='seed'}
        model=lgb.LGBMClassifier(**params,n_jobs=threads,verbosity=-1,random_state=CFG['tree']['seed'])
        model.fit(aa,y)
        prob=np.clip(model.predict_proba(pp)[:,1],1e-6,1-1e-6)
        tree[b:end]=np.log(prob/(1-prob)).reshape(-1,80)
    return linear,tree


def pool_pick(F,C,R,score):
    f=np.array(list(combinations(F[:6],3)));c=np.array(list(combinations(C[:8],2)));r=R[:6]
    ff=np.repeat(f,len(c)*len(r),axis=0)
    cc=np.tile(np.repeat(c,len(r),axis=0),(len(f),1))
    rr=np.tile(r,len(f)*len(c))[:,None]
    candidates=np.concatenate([ff,cc,rr],axis=1)
    ok=(np.diff(np.sort(candidates,axis=1),axis=1)!=0).all(1)
    if not ok.any():return take_roles(F,C,R)[0],True
    candidates=candidates[ok]
    return candidates[int(np.argmax(score[candidates].sum(1)))],False


def hits_and_pay(picks,mat):
    hits=np.take_along_axis(mat,picks[:len(mat)],axis=1).sum(1).astype(int)
    return hits,np.asarray(payout(5,hits,covered=6),dtype=float)


def metric(picks,mat,periods,idx):
    hits,pay=hits_and_pay(picks,mat);h=hits[idx];p=pay[idx]
    count=len(idx)//30;phase=p[:count*30].reshape(count,30).sum(1)-360
    return {'n':len(idx),'mean_hits':float(h.mean()),'hit_z':float((h.mean()-1.5)*np.sqrt(len(h))/kfeat.null_stats(6)[1]),
        'p_ge4':float((h>=4).mean()),'p_ge5':float((h>=5).mean()),'rtp':float(p.sum()/(12*len(h))),
        'without_largest_rtp':float((p.sum()-p.max())/(12*len(h))),'largest_payout':float(p.max()),
        'histogram':np.bincount(h,minlength=7).tolist(),'complete_phases':count,'phase_profit_rate':float((phase>0).mean()),
        'first':periods[idx[0]],'last':periods[idx[-1]]}


def run(seed=None,threads=2):
    start=time.time();periods,dates,mat,pos,wd=kfeat.load()
    if periods[-1]!=CFG['data_cutoff']:raise ValueError('Frozen cutoff changed')
    if seed is not None:
        rng=np.random.default_rng(seed);order=np.argsort(rng.random(mat.shape),axis=1)[:,:20]
        mat=np.zeros_like(mat);pos=np.zeros_like(pos)
        np.put_along_axis(mat,order,1,axis=1);np.put_along_axis(pos,order,np.broadcast_to(np.arange(1,21),(len(mat),20)),axis=1)
    store,F,good=replay_sources(mat,periods)
    picks,C,R,credit=baseline_bank(store,F,good,mat)
    X,fnames=kfeat.build(mat,pos,wd)
    fr=np.argsort(F,axis=1) # inverse rank, number-indexed
    rr=np.argsort(R,axis=1)
    extra=[1-fr/79,1-rr/79]
    for key in store:
        v=store[key]
        if key=='fusion_raw':v=v/(v.sum(1,keepdims=True)+1e-6)*20
        extra.append(v)
    X=np.concatenate([X,np.stack(extra,axis=2)],axis=2)
    ls,ts=learned_scores(X,mat,threads)
    fallbacks=0
    for name,scores in [('linear_pool321',ls),('tree_pool321',ts)]:
        chosen=picks['home321'].copy()
        for t in range(START,len(mat)+1):
            chosen[t],fb=pool_pick(F[t],C[t],R[t],scores[t]);fallbacks+=int(fb)
        picks[name]=chosen
    arms=['home321','probability_residual321','cold365_321','linear_pool321','tree_pool321']
    rewards=np.stack([np.minimum(np.log1p(hits_and_pay(picks[n],mat)[1]/12),3) for n in arms])
    weights=np.full(len(arms),1/len(arms));adaptive=picks['home321'].copy();allocation=[]
    for t in range(START,len(mat)+1):
        i=int(np.argmax(weights));adaptive[t]=picks[arms[i]][t];allocation.append(i)
        if t<len(mat):
            w=weights*np.exp(CFG['meta']['eta']*(rewards[:,t]-rewards[:,t].max()))
            weights=(1-CFG['meta']['share'])*w/w.sum()+CFG['meta']['share']/len(arms)
    picks['adaptive_pool321']=adaptive
    dev=np.array([i for i,p in enumerate(periods) if i>=START and p<'2026001'])
    yy=np.array([i for i,p in enumerate(periods) if i>=START and p>='2026001'])
    segments={'development':dev,'2026_exploratory':yy,'recent60_exploratory':yy[-60:]}
    result={'seed':seed,'data_last':periods[-1],'n_draws':len(mat),'seconds':time.time()-start,'metrics':{},'fallbacks':fallbacks}
    for name in NAMES:result['metrics'][name]={key:metric(picks[name],mat,periods,idx) for key,idx in segments.items()}
    result['development_champion']=max(NAMES,key=lambda n:(result['metrics'][n]['development']['phase_profit_rate'],result['metrics'][n]['development']['rtp']))
    result['slot_credit']={key:{'fusion_hits':float(credit[idx,0].mean()),'cold_hits':float(credit[idx,1].mean()),'residual_hits':float(credit[idx,2].mean())} for key,idx in segments.items()}
    result['adaptive_next']={'arms':arms,'weights':weights.tolist()}
    if seed is None:
        np.savez_compressed(HERE/'home_predictions.npz',periods=np.array(periods),mat=mat,**picks)
        (HERE/'real_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('SOURCE_PREVIEW',sorted((picks['home321'][-1]+1).tolist()),flush=True)
        for name in NAMES:print(name,result['metrics'][name]['2026_exploratory'],flush=True)
        print('seconds',result['seconds'],'champion',result['development_champion'],'credit',result['slot_credit'],flush=True)
    else:
        dest=HERE/'nulls';dest.mkdir(exist_ok=True)
        (dest/f'seed_{seed}.json').write_text(json.dumps(result),encoding='utf-8')
        print('null',seed,'seconds',result['seconds'],flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--null-seed',type=int);ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args();run(args.null_seed,args.threads)
