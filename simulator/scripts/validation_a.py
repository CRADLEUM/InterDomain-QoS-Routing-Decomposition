import argparse
import concurrent.futures
import copy
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from validation_worlds import world
from gtnq.qos import loss_to_cost
from gtnq.interdomain import ledger

HERE=Path(__file__).resolve().parent
BIN=None
TMP=None
FILES=['validation_a.py','validation_native.cpp','validation_pub.hpp','validation_worlds.py']
GRID=list(itertools.product(('wide','p3'),('2D','3D'),(8,64),(1,3)))
WORK=HERE.parent/'runs'/'paperb_rev5'

def compile_native():
    global TMP,BIN
    if BIN is None:
        TMP=tempfile.TemporaryDirectory(prefix='validation-native-')
        exe=Path(TMP.name)/'run'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math',
                        str(HERE/'validation_native.cpp'),'-o',str(exe)],check=True)
        BIN=exe
    return BIN

def encode(net,offers,publisher_rng,period):
    assert len(net.domains)==12 and len(offers)==2000
    policy=ledger.AdvertisementPolicy(period=period,trigger=.25,trigger_mode='drift_symmetric',
        commit_latency=2.,level='pathlet',q=3,stagger=True,period_spread=.3)
    pub=ledger.Publisher(net,policy,rng=copy.deepcopy(publisher_rng))
    lines=[]
    for i,d in enumerate(net.domains):
        g=d.graph
        assert (d.offset,d.n,len(d.border))==(30*i,30,4)
        assert np.array_equal(g.link_id,np.arange(g.num_edges)//2)
        assert len(set(map(tuple,g.edge_index.T.tolist())))==g.num_edges
        lines.append(f'{pub._period[i]} {pub._next_due[i]} {g.num_edges}')
        lines.append(' '.join(map(str,d.border)))
        for (u,v),(delay,cap,loss,bw) in zip(g.edge_index.T.tolist(),g.edge_attr.tolist()):
            assert bw==cap
            lines.append(f'{u} {v} {delay} {bw} {loss}')
    lines.append(str(len(net.links)))
    for e in net.links:
        a=net.to_global(e.a_domain,e.a_node);b=net.to_global(e.b_domain,e.b_node)
        assert e.a_node in net.domains[e.a_domain].border and e.b_node in net.domains[e.b_domain].border
        lines.append(f'{a} {b} {e.delay_ms} {e.free} {e.loss}')
    for i,r in enumerate(offers):
        assert r.idx==i and r.bandwidth==r.b_min
        lines.append(f'{r.src} {r.dst} {r.arrival} {r.duration} {r.b_min} {r.d_max} {loss_to_cost(r.l_max)}')
    return ('\n'.join(lines)+'\n').encode('ascii')

def run_encoded(payload,level,aware=True,M=8,R=3,trigger=.25,rate=0):
    header=f'{level} {int(aware)} {M} {R} {rate} {trigger}\n'.encode('ascii')
    raw=subprocess.check_output([str(compile_native())],input=header+payload)
    rec=json.loads(raw)
    events=rec['events']
    assert len(events)==1600 and all(0<=adm<=min(tries,1) and tries<=R for adm,tries in events)
    attempted=sum(t>0 for _,t in events)
    admitted=sum(a for a,_ in events)
    rec.update(offered=len(events),attempted=attempted,admitted=admitted,
        blocked=len(events)-admitted,no_candidate=len(events)-attempted,
        setup_exhausted=attempted-admitted,attempts_total=sum(t for _,t in events),
        setup_failures=sum(t>0 and not (a and t==1) for a,t in events),
        crankback_installs=sum(a and t>1 for a,t in events))
    assert rec['pub_bytes']==sum(rec['budget']['spent'])
    return rec

def run_native(net,offers,publisher_rng,level,aware=True,M=8,R=3,period=40.,trigger=.25,rate=0):
    return run_encoded(encode(net,offers,publisher_rng,period),level,aware,M,R,trigger,rate)

def fingerprint():
    return {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES}

COUNTERS=('offered','admitted','blocked','attempted','no_candidate','setup_exhausted',
          'setup_failures','attempts_total','crankback_installs','pub_bytes',
          'pub_period_updates','pub_trigger_updates')

def reference_records():
    old=WORK.parent/'paperb_rev4'
    base=WORK.parent/'paperb_rev2'/'study2_summaries.json'
    aware=old/'a01_study2_aware'/'study2_summaries_aware.json'
    rows={}
    for mode,source in [('2D',base),('3D',aware)]:
        data=json.loads(source.read_text())['results']
        for short,tag in [('wide','mesh_widest'),('p3','pathlet3')]:
            for r in data[f's2|drift_symmetric|{tag}|advertised_shortest']:
                seed=r['seed']
                rows[(seed,short,mode,3)]={k:r[k] for k in COUNTERS}
                if mode=='3D' or short=='p3':
                    ref=old/'rq3_replay'/'one'/f'{tag}_{mode}_{seed}.json'
                    one=json.loads(ref.read_text())
                    rows[(seed,short,mode,1)]={k:one[k] for k in COUNTERS}
    assert len(rows)==140
    return rows

def parity(job):
    from gtnq.interdomain import experiment as ex
    import run_paperb_rev2 as rv
    seed,refs=job
    cfg=ex.RunConfig(spec=rv.BASE_SPEC,graph_cfg=rv.load_link_cfg(),policy=None,
                     n_requests=2000,warmup_requests=400)
    net=ex.build_internetwork(cfg.spec,np.random.default_rng(seed),cfg.graph_cfg)
    offers=ex.make_requests(net,cfg,np.random.default_rng(seed+10000))
    payload=encode(net,offers,np.random.default_rng(seed+30000),40.)
    results=[]
    for (s,level,mode,R),ref in refs.items():
        assert s==seed
        rec=run_encoded(payload,level,mode=='3D',8,R)
        actual={k:rec[k] for k in COUNTERS}
        assert ref==actual,(seed,level,mode,R,ref,actual)
        results.append(dict(seed=seed,summary=level,search=mode,M=8,R=R,**actual))
    return results

def simulate(index):
    net,offers,rng,hashes=world('A',index)
    payload=encode(net,offers,rng,40.)
    rows=[]
    for level,mode,M,R in GRID:
        rec=run_encoded(payload,level,mode=='3D',M,R)
        events=''.join(str(4*a+t) for a,t in rec.pop('events'))
        budget=rec.pop('budget')
        assert budget['skipped_timer']==budget['skipped_drift']==0
        rows.append(dict(summary=level,search=mode,M=M,R=R,events=events,**rec))
    return dict(index=index,inputs=hashes,encoded_sha256=hashlib.sha256(payload).hexdigest(),
                rows=rows)

def check(dest):
    refs=reference_records()
    parity_data=json.loads((dest/'parity.json').read_text())
    assert parity_data['source_sha256']==fingerprint()
    for row in parity_data['rows']:
        key=(row['seed'],row['summary'],row['search'],row['R'])
        assert refs.pop(key)=={k:row[k] for k in COUNTERS} and row['M']==8
    assert not refs
    assert len(list(dest.glob('world_*.json')))==40
    seen=set()
    for i in range(40):
        d=json.loads((dest/f'world_{i:02d}.json').read_text())
        assert d['index']==i and len(d['rows'])==16
        net,offers,rng,h=world('A',i)
        assert d['inputs']==h and d['encoded_sha256']==hashlib.sha256(encode(net,offers,rng,40.)).hexdigest()
        for feature in ('topology','traffic','timer'):
            assert h[feature] not in seen
            seen.add(h[feature])
        for r,cell in zip(d['rows'],GRID):
            assert (r['summary'],r['search'],r['M'],r['R'])==cell
            e=list(map(int,r['events']))
            assert len(e)==r['offered']==1600 and all(x!=4 and x%4<=r['R'] for x in e)
            assert sum(x>0 for x in e)==r['attempted']==1600-r['no_candidate']
            assert sum(x>4 for x in e)==r['admitted']==1600-r['blocked']
            assert sum(0<x<4 for x in e)==r['setup_exhausted']==r['blocked']-r['no_candidate']
            assert sum(x%4 for x in e)==r['attempts_total']
            assert sum(x>5 for x in e)==r['crankback_installs']
            assert sum(x not in (0,5) for x in e)==r['setup_failures']
            n=r['pub_period_updates']+r['pub_trigger_updates']
            assert n>0 and 13*n*32<=r['pub_bytes']<=37*n*32 and r['pub_bytes']%32==0
            if r['summary']=='wide': assert r['pub_bytes']==13*n*32
    print('A verified: 140 reference trajectories x 12 counters, 640 validation trajectories, '
          '1,024,000 scored offers and all common inputs.')

def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=1)
        f.write('\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--out',type=Path)
    g.add_argument('--check',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    if args.check:
        check(args.check)
        return
    dest=args.out
    dest.mkdir(exist_ok=False,parents=True)
    sources=fingerprint()
    compile_native()
    refs=reference_records()
    jobs=[(s,{k:v for k,v in refs.items() if k[0]==s}) for s in range(70000,70020)]
    t0=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('fork')) as pool:
        matched=[]
        for part in pool.map(parity,jobs):
            matched.extend(part)
            print(f'Parity {len(matched)}/140 after {time.monotonic()-t0:.1f}s',flush=True)
        save(dest/'parity.json',dict(source_sha256=sources,rows=matched))
        pending=[pool.submit(simulate,i) for i in range(40)]
        for n,job in enumerate(concurrent.futures.as_completed(pending),1):
            data=job.result()
            save(dest/f"world_{data['index']:02d}.json",data)
            print(f'A {n*16}/640 after {time.monotonic()-t0:.1f}s',flush=True)
    check(dest)

if __name__=='__main__':
    main()
