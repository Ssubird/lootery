"""Freeze research forecasts after official draws; never rewrite an earlier forecast.

Downloads are separate snapshots. Raw project inputs and ledger_v2 remain intact.
Unknown draw order is represented by expected order 10.5, with explicit provenance.
No purchase action is performed and forecasts are not profitability guarantees.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import kfeat
from hybrid_experiment import pipeline,PLAYS,NAMES,CONFIG
from set_math import expected_return,payout
from common import hyper_pmf

URL='https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice?name=kl8&issueCount=10'
TZ=dt.timezone(dt.timedelta(hours=8))


def official_snapshot():
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request(URL,headers={'User-Agent':'Mozilla/5.0','Referer':'https://www.cwl.gov.cn/'})
    raw=opener.open(req,timeout=20).read()
    data=json.loads(raw)
    if not data.get('result'):raise ValueError('Official response has no draws')
    digest=hashlib.sha256(raw).hexdigest()
    dest=HERE/'official_snapshots';dest.mkdir(exist_ok=True)
    (dest/f'{data["result"][0]["code"]}_{digest[:12]}.json').write_bytes(raw)
    # Retain earlier official snapshots, so daily runs remain usable beyond the API's
    # ten-draw window without modifying the project's source history.
    merged={}
    for file in sorted(dest.glob('*.json')):
        for row in json.loads(file.read_text(encoding='utf-8')).get('result',[]):
            if row['code'] in merged and merged[row['code']]['red']!=row['red']:
                raise ValueError(f'Official result changed for {row["code"]}; reconcile before predicting')
            merged[row['code']]=row
    data['result']=sorted(merged.values(),key=lambda r:r['code'],reverse=True)
    return data,digest


def extended_data(data):
    periods,dates,mat,pos,wd=kfeat.load()
    extra=sorted([r for r in data['result'] if r['code']>periods[-1]],key=lambda r:r['code'])
    unknown=[]
    for r in extra:
        numbers=[int(v) for v in r['red'].split(',')]
        if len(numbers)!=20 or len(set(numbers))!=20 or not all(1<=v<=80 for v in numbers):raise ValueError('Bad official draw')
        day=dt.date.fromisoformat(r['date'][:10])
        if day!=dates[-1]+dt.timedelta(days=1):raise ValueError('Missing draw day; expand official history before predicting')
        row=np.zeros(80);row[np.array(numbers)-1]=1
        periods.append(r['code']);dates.append(day)
        mat=np.vstack([mat,row]);pos=np.vstack([pos,row*10.5])
        unknown.append(r['code'])
    wd=np.array([d.weekday() for d in dates]+[(dates[-1]+dt.timedelta(days=1)).weekday()],dtype=float)
    return periods,dates,mat,pos,wd,unknown


def settle_old(data):
    drawn={r['code']:set(map(int,r['red'].split(','))) for r in data['result']}
    entries=[json.loads(s) for s in (HERE.parent/'ledger_v2.jsonl').read_text(encoding='utf-8').splitlines()]
    settled=[]
    for e in entries:
        if e['target'] not in drawn:continue
        if 'plays' in e:
            games={label:(len(set(nums)&drawn[e['target']]),len(nums)) for label,nums in e['plays'].items()}
            pay=cost=0;details={}
            for label,(h,c) in games.items():
                k=5 if '选5' in label else 4 if '选4' in label else 3 if '选3' in label else 10
                p=payout(k,h,covered=c);co=2*math.comb(c,k)
                details[label]={'hits':h,'payout':p,'cost':co};pay+=p;cost+=co
            settled.append({'target':e['target'],'track':e.get('track'),'written':e['written'],'plays':details,'cost':cost,'payout':pay,'net':pay-cost})
        else:
            settled.append({'target':e['target'],'track':e.get('track'),'written':e['written'],'top5_hits':len(set(e['top10'][:5])&drawn[e['target']])})
    (HERE/'old_ledger_settlement.json').write_text(json.dumps(settled,ensure_ascii=False,indent=2),encoding='utf-8')
    return settled


def settle_shadow(data):
    ledger=HERE/'shadow_ledger.jsonl'
    if not ledger.exists():return
    drawn={r['code']:set(map(int,r['red'].split(','))) for r in data['result']}
    entries=[json.loads(s) for s in ledger.read_text(encoding='utf-8').splitlines() if s.strip()]
    tracks={};details=[]
    for e in entries:
        if e['target'] not in drawn:continue
        # A local timestamp/hash is an audit aid, not independent proof of prior publication.
        for play,(k,c) in PLAYS.items():
            null=hyper_pmf(c);cost=2*math.comb(c,k)
            for name,pred in e['forecasts'][play].items():
                h=len(set(pred['numbers'])&drawn[e['target']])
                pay=float(payout(k,h,covered=c))
                key=f'{play}__{name}'
                tr=tracks.setdefault(key,{'n':0,'cost':0.0,'payout':0.0,'log_e':0.0})
                tr['n']+=1;tr['cost']+=cost;tr['payout']+=pay
                tr['log_e']+=math.log(max(pred['model_implied_hit_distribution'][h],1e-300))-math.log(null[h])
                details.append({'target':e['target'],'track':key,'hits':h,'cost':cost,'payout':pay})
    for tr in tracks.values():
        tr['net']=tr['payout']-tr['cost'];tr['rtp']=tr['payout']/tr['cost']
    # Equal-weight mixture, retaining mass of tracks with no settled draws.
    log_values=[tracks.get(f'{p}__{n}',{}).get('log_e',0.0) for p in PLAYS for n in NAMES]
    maxlog=max(log_values)
    log_family=maxlog+math.log(sum(math.exp(v-maxlog) for v in log_values)/len(log_values))
    result={'settled':details,'tracks':tracks,'family_mixture_log_e':log_family,
        'family_mixture_e':math.exp(log_family) if log_family<700 else None,
        'label':'paper predictions; an e-value tests uniform hits, not profitability; timestamps are locally recorded'}
    (HERE/'shadow_settlement.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    torch.set_num_threads(4)
    data,digest=official_snapshot()
    periods,dates,mat,pos,wd,unknown=extended_data(data)
    target_day=dates[-1]+dt.timedelta(days=1)
    now=dt.datetime.now(TZ)
    if target_day!=now.date():raise ValueError('Official history is stale or next target is not today')
    # The official scheduled draw is 21:30; freeze earlier than 21:00 to allow publication delays.
    if now.time()>=dt.time(21,0):raise ValueError('Too close to target draw; do not label a new forecast prospective')
    target=str(int(periods[-1])+1)
    ledger=HERE/'shadow_ledger.jsonl'
    settle_shadow(data)
    if ledger.exists() and any(json.loads(s)['target']==target for s in ledger.read_text(encoding='utf-8').splitlines()):
        raise ValueError(f'{target} is already frozen; previous forecasts cannot be replaced')
    settled=settle_old(data)
    out,fit,tie=pipeline(mat,pos,wd,periods,CONFIG['neural_seeds'][0])
    champions=json.loads((HERE/'real_results.json').read_text(encoding='utf-8'))['development_champions']
    forecasts={}
    for play,(k,c) in PLAYS.items():
        forecasts[play]={}
        for name in NAMES:
            s=out[play][name][-1]
            chosen=np.argsort(-(s+tie[-1]))[:c]
            value=expected_return(s,chosen,k,k=20)
            forecasts[play][name]={'numbers':sorted((chosen+1).tolist()),'development_selected':name==champions[play],
                'model_implied_return_ratio':float(value['return_ratio']),
                'model_implied_hit_distribution':value['hit_distribution'].tolist(),
                'pick10_floating_top_prize_assumption':value['ten_top_prize_assumption']}
    entry={'target':target,'written_local':dt.datetime.now(TZ).isoformat(),'target_date':target_day.isoformat(),
        'cutoff':periods[-1],'official_source':URL,'official_snapshot_sha256':digest,
        'protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256((HERE/'hybrid_experiment.py').read_bytes()).hexdigest(),
        'math_source_sha256':hashlib.sha256((HERE/'set_math.py').read_bytes()).hexdigest(),
        'unknown_exit_order_periods':unknown,'order_fallback':'expected order 10.5; early/late flags unavailable, not guessed',
        'evidence':'research shadow; model-implied probabilities are not established true probabilities',
        'forecasts':forecasts}
    serialized=json.dumps(entry,ensure_ascii=False)+'\n'
    with ledger.open('a',encoding='utf-8') as f:f.write(serialized)
    print(json.dumps({'target':target,'written_local':entry['written_local'],'old_settlement':settled,
        'champion_picks':{p:forecasts[p][champions[p]] for p in PLAYS}},ensure_ascii=False,indent=2))
