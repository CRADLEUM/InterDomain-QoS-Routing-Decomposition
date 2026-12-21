from pathlib import Path
import sys,os,concurrent.futures,json,argparse,time
sys.path.insert(0,str(Path.cwd()/'scripts'))
import run_paperb_rev4 as runner
import paperb_rev4_data as d
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--workers',type=int,default=4)
    args=a.parse_args()
    assert runner.source_fingerprints()==d.source_hashes()
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    jobs=[]
    for seed in d.WORLDS:
        for tag,aware in [('pathlet3',True),('pathlet3',False),('mesh_widest',True)]:
            key=tag+('_3D' if aware else '_2D')
            jobs.append(runner.make_task(key,d.SHORT,seed,runner.rv.load_link_cfg(),period=40.,max_attempts=1,bandwidth_dominance=aware,**runner._sum(tag)))
    (out/'protocol.json').write_text(json.dumps(dict(sources=d.plan_hashes(),tasks=jobs,python=sys.version,numpy=d.np.__version__),indent=1))
    t=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=__import__("multiprocessing").get_context("fork")) as e:
        fs=[e.submit(runner._worker,job) for job in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(fs),1):
            key,seed,row=f.result()
            assert d.validate(row) and row['attempts_total']==row['attempted'] and row['offered']==1600 and row['seed']==seed
            (out/f'{key}_{seed}.json').write_text(json.dumps(row,indent=1))
            print(i,key,seed,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__': main()
