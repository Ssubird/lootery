from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import hashlib
import json
import time

HERE=Path(__file__).resolve().parent

def one(seed):
    from home_experiment import run
    return run(seed,threads=2)

if __name__=='__main__':
    cfg=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    manifest=json.loads((HERE/'run_manifest.json').read_text(encoding='utf-8'))
    for filename,info in manifest['inputs'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError(f'Frozen source/input changed: {filename}')
    seeds=range(cfg['null_seed_start'],cfg['null_seed_start']+cfg['null_histories'])
    pending=[s for s in seeds if not (HERE/'nulls'/f'seed_{s}.json').exists()]
    start=time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(one,s):s for s in pending}
        for n,f in enumerate(as_completed(jobs),1):
            r=f.result();print(f'completed {n}/{len(pending)} seed {r["seed"]} elapsed {time.time()-start:.0f}s',flush=True)
    print('complete',cfg['null_histories'],'fair histories',flush=True)
