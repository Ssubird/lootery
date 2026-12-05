"""Retrain the entire declared new pipeline on every fair history; bounded CPU pool."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent


def one(seed):
    # The exact source executed for the original batch is kept for reproducible resumes.
    from executed_source_hybrid_experiment import run
    return run(seed,threads=2)


if __name__=="__main__":
    config=json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
    import hashlib
    manifest=json.loads((HERE/"run_manifest.json").read_text(encoding="utf-8"))
    for filename,info in manifest["snapshots"].items():
        path=Path(filename)
        if path.name=='hybrid_experiment.py':
            path=HERE/'executed_source_hybrid_experiment.py'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError(f'Frozen input or source changed: {path}')
    seeds=range(config["null_seed_start"],config["null_seed_start"]+config["null_histories"])
    pending=[s for s in seeds if not (HERE/"nulls"/f"seed_{s}.json").exists()]
    start=time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(one,s):s for s in pending}
        for n,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(f"completed {n}/{len(pending)} seed {r['seed']} elapsed {time.time()-start:.0f}s",flush=True)
    print(f"all {config['null_histories']} histories present; elapsed {time.time()-start:.0f}s",flush=True)
