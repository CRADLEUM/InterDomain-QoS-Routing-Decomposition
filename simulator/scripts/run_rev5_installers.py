import argparse
import concurrent.futures
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_paperb_rev2 as rv
import run_paperb_rev4 as r4

INSTALLERS=('advertised_path','end_to_end')
TAGS=('mesh_widest','pathlet3')
WORLDS=range(70000,70020)
TIMING=('enum_ms_per_offer','rank_ms_per_decision','fresh_view_advertise_s')

def key(installer,R,tag):
    return f'{installer}|Lc2.0|R{R}|{tag}'

def tasks(installers=INSTALLERS,seeds=None):
    link=rv.load_link_cfg()
    out=[]
    for installer in installers:
        for R in (1,3):
            for tag in TAGS:
                for seed in WORLDS:
                    if seeds is None or seed in seeds:
                        out.append(r4.make_task(key(installer,R,tag),'advertised_shortest',seed,link,
                            period=40.0,trigger_mode='drift_symmetric',commit_latency=2.0,k=8,
                            max_attempts=R,installer=installer,bandwidth_dominance=True,**r4._sum(tag)))
    return out

def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if k not in TIMING}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--collect',type=Path,nargs='+')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--installers',nargs='+',choices=INSTALLERS,default=list(INSTALLERS))
    p.add_argument('--seeds',type=int,nargs='+')
    args=p.parse_args()
    seeds=set(args.seeds) if args.seeds else None
    raw={}
    if args.collect:
        for f in args.collect:
            data=json.loads(f.read_text())
            if set(data)=={'results'}: data=data['results']
            for k,v in data.items():
                assert k not in raw
                raw[k]=v
    else:
        todo=tasks(args.installers,seeds)
        part=args.out.with_name(args.out.name+'.part')
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n,(k,seed,rec) in enumerate(pool.map(r4._worker,todo,chunksize=1),1):
                raw.setdefault(k,{})[str(seed)]=rec
                if n%10==0:
                    part.write_text(json.dumps(raw))
                    print(f'{n}/{len(todo)}',flush=True)
        part.unlink(missing_ok=True)
    results={}
    for installer in args.installers:
        for R in (1,3):
            for tag in TAGS:
                k=key(installer,R,tag)
                rows={str(s):clean(raw[k][str(s)]) for s in WORLDS if seeds is None or s in seeds}
                assert all(r['seed']==int(s) and r['offered']==1600 for s,r in rows.items())
                results[k]=rows
    with args.out.open('x') as f:
        json.dump(dict(results=results),f,sort_keys=True,indent=1,allow_nan=False)
        f.write('\n')
    print('Wrote',sum(map(len,results.values())),'trajectories.')

if __name__=='__main__':
    main()
