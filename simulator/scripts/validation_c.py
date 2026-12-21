import argparse
import concurrent.futures
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import validation_worlds as vw
import validation_a as va
import run_paperb_rev2 as old
from gtnq.interdomain.internetwork import build_internetwork
from gtnq.qos import QoSClass, Request

HERE=Path(__file__).resolve().parent
WORK=HERE.parent/'runs'/'paperb_rev5'
FILES=['validation_c.py','validation_a.py','validation_native.cpp','validation_pub.hpp','validation_worlds.py']
STUDY_C=3
DELAYS=(0.0,0.5,2.0,10.0)
LITERAL={0.0:'0.',0.5:'0.5',2.0:'2.',10.0:'10.'}
NEEDLE='pending[i].emplace_back(r.now+2.,live[i]);'
CELLS=list(itertools.product(('wide','p3'),(1,3)))
GRID=list(itertools.product(DELAYS,('wide','p3'),(1,3)))
COUNTERS=va.COUNTERS
REFERENCE={0.0:range(70000,70020),0.5:range(70000,70020),10.0:range(70000,70010)}
BINS=None
TMP=None

def world(study,index):
    ss=np.random.SeedSequence([vw.MASTER,int(study),int(index)])
    ir,peer,endpts,arrivals,holds,sizes,pub=[np.random.default_rng(s) for s in ss.spawn(7)]
    net=build_internetwork(old.BASE_SPEC,vw.Streams(ir,peer),old.load_link_cfg())
    top=vw.digest([[(d.border,d.graph.edge_index.tolist(),d.graph.edge_attr.tolist()) for d in net.domains],
                   [vars(l) for l in net.links]])
    offers=[]
    t=0.
    qos=QoSClass(name='interdomain',d_max=300.,b_min=10.,l_max=.05)
    for i in range(2000):
        t+=float(arrivals.exponential(1.))
        a,b=map(int,endpts.choice(net.n_domains,2,replace=False))
        src=net.to_global(a,int(endpts.integers(net.domains[a].n)))
        dst=net.to_global(b,int(endpts.integers(net.domains[b].n)))
        sizes.random()
        offers.append(Request(idx=i,src=src,dst=dst,qos=qos,bandwidth=20.,arrival=t,
                              duration=float(holds.exponential(60.))))
    hashes={'topology':top,'traffic':vw.digest([(r.src,r.dst,r.arrival,r.duration) for r in offers]),
            'bandwidth':vw.digest([r.bandwidth for r in offers]),'timer':vw.digest(pub.bit_generator.state)}
    return net,offers,pub,hashes

def build():
    global BINS,TMP
    if BINS is None:
        src=(HERE/'validation_native.cpp').read_text()
        assert src.count(NEEDLE)==1
        TMP=tempfile.TemporaryDirectory(prefix='validation-c-')
        bins={}
        for delay in DELAYS:
            text=src.replace(NEEDLE,NEEDLE.replace('r.now+2.','r.now+'+LITERAL[delay]))
            assert float(LITERAL[delay])==delay and (text==src)==(delay==2.0)
            folder=Path(TMP.name)/LITERAL[delay].replace('.','_')
            folder.mkdir()
            (folder/'validation_native.cpp').write_text(text)
            (folder/'validation_pub.hpp').write_bytes((HERE/'validation_pub.hpp').read_bytes())
            subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math',
                            str(folder/'validation_native.cpp'),'-o',str(folder/'run')],check=True)
            bins[delay]=folder/'run'
        BINS=bins
    return BINS

def run(delay,payload,level,R):
    header=f'{level} 1 8 {R} 0 0.25\n'.encode('ascii')
    rec=json.loads(subprocess.check_output([str(build()[delay])],input=header+payload))
    events=rec['events']
    assert len(events)==1600 and all(0<=adm<=min(tries,1) and tries<=R for adm,tries in events)
    attempted=sum(t>0 for _,t in events)
    admitted=sum(a for a,_ in events)
    rec.update(offered=len(events),attempted=attempted,admitted=admitted,
        blocked=len(events)-admitted,no_candidate=len(events)-attempted,
        setup_exhausted=attempted-admitted,attempts_total=sum(t for _,t in events),
        setup_failures=sum(t>0 and not (a and t==1) for a,t in events),
        crankback_installs=sum(a and t>1 for a,t in events))
    budget=rec.pop('budget')
    assert rec['pub_bytes']==sum(budget['spent'])
    assert budget['skipped_timer']==budget['skipped_drift']==0
    rec['events']=''.join(str(4*a+t) for a,t in events)
    return rec

def fingerprint():
    return {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES}

def plan_digest():
    digest=hashlib.sha256((WORK/'PLAN_C.md').read_bytes()).hexdigest()
    assert digest==(WORK/'PLAN_C.sha256').read_text().split()[0]
    return digest

def references(path):
    refs={}
    for (seed,level,mode,R),row in va.reference_records().items():
        if mode=='3D':
            refs[(2.0,seed,level,R)]=row
    assert len(refs)==80
    if path is not None:
        for row in json.loads(Path(path).read_text())['rows']:
            key=(float(row['commit_delay']),row['seed'],row['summary'],row['R'])
            assert key not in refs and key[0]!=2.0
            refs[key]={k:row[k] for k in COUNTERS}
        want={(2.0,s,l,r) for s in range(70000,70020) for l,r in CELLS}
        want|={(d,s,l,r) for d,seeds in REFERENCE.items() for s in seeds for l,r in CELLS}
        assert set(refs)==want and len(refs)==280
    return refs

def parity(job):
    from gtnq.interdomain import experiment as ex
    seed,refs=job
    cfg=ex.RunConfig(spec=old.BASE_SPEC,graph_cfg=old.load_link_cfg(),policy=None,
                     n_requests=2000,warmup_requests=400)
    net=ex.build_internetwork(cfg.spec,np.random.default_rng(seed),cfg.graph_cfg)
    offers=ex.make_requests(net,cfg,np.random.default_rng(seed+10000))
    payload=va.encode(net,offers,np.random.default_rng(seed+30000),40.)
    rows=[]
    for (delay,s,level,R),ref in sorted(refs.items()):
        assert s==seed
        rec=run(delay,payload,level,R)
        actual={k:rec[k] for k in COUNTERS}
        assert ref==actual,(delay,seed,level,R,ref,actual)
        rows.append(dict(commit_delay=delay,seed=seed,summary=level,R=R,**actual))
    return rows

def replay_a(index):
    stored=json.loads((WORK/'A'/f'world_{index:02d}.json').read_text())
    net,offers,rng,hashes=world(1,index)
    payload=va.encode(net,offers,rng,40.)
    assert hashes==stored['inputs'] and hashlib.sha256(payload).hexdigest()==stored['encoded_sha256']
    done=0
    for row in stored['rows']:
        if row['search']=='3D' and row['M']==8:
            rec=run(2.0,payload,row['summary'],row['R'])
            assert rec['events']==row['events'] and all(rec[k]==row[k] for k in COUNTERS)
            done+=1
    assert done==4
    return done

def implementation_checks(pool,reference):
    refs=references(reference)
    seeds=sorted({k[1] for k in refs})
    matched=[]
    for part in pool.map(parity,[(s,{k:v for k,v in refs.items() if k[1]==s}) for s in seeds]):
        matched.extend(part)
    assert len(matched)==len(refs)
    replayed=sum(pool.map(replay_a,range(40)))
    assert replayed==160
    assert world(2,0)[3]==vw.world('B',0)[3]
    return matched,replayed

def simulate(index):
    net,offers,rng,hashes=world(STUDY_C,index)
    payload=va.encode(net,offers,rng,40.)
    rows=[dict(commit_delay=delay,summary=level,R=R,**run(delay,payload,level,R)) for delay,level,R in GRID]
    return dict(index=index,inputs=hashes,encoded_sha256=hashlib.sha256(payload).hexdigest(),rows=rows)

def earlier_inputs():
    seen=set()
    for i in range(40):
        d=json.loads((WORK/'A'/f'world_{i:02d}.json').read_text())['inputs']
        seen|={d[k] for k in ('topology','traffic','timer')}
    for i in range(20):
        d=json.loads((WORK/'B'/f'{i:02}.json').read_text())[0]['inputs']
        seen|={d[k] for k in ('topology','traffic','timer')}
    assert len(seen)==180
    return seen

def check(dest):
    data=json.loads((dest/'parity.json').read_text())
    assert data['source_sha256']==fingerprint() and data['plan_sha256']==plan_digest()
    assert data['experiment_a_trajectories_reproduced']==160
    refs=references(dest/'python_reference.json')
    for row in data['rows']:
        key=(row['commit_delay'],row['seed'],row['summary'],row['R'])
        assert refs.pop(key)=={k:row[k] for k in COUNTERS}
    assert not refs
    assert len(list(dest.glob('world_*.json')))==40
    seen=earlier_inputs()
    for i in range(40):
        d=json.loads((dest/f'world_{i:02d}.json').read_text())
        assert d['index']==i and len(d['rows'])==16
        net,offers,rng,h=world(STUDY_C,i)
        assert d['inputs']==h and d['encoded_sha256']==hashlib.sha256(va.encode(net,offers,rng,40.)).hexdigest()
        for feature in ('topology','traffic','timer'):
            assert h[feature] not in seen
            seen.add(h[feature])
        for r,cell in zip(d['rows'],GRID):
            assert (r['commit_delay'],r['summary'],r['R'])==cell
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
    print('C verified: 280 reference trajectories x 12 counters, 160 reproduced Experiment A '
          'trajectories, 640 new trajectories, 1,024,000 scored offers and all common inputs.')

def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=1)
        f.write('\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--out',type=Path)
    g.add_argument('--check',type=Path)
    g.add_argument('--precheck',action='store_true')
    p.add_argument('--reference',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    if args.check:
        check(args.check)
        return
    plan=plan_digest()
    sources=fingerprint()
    build()
    t0=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('fork')) as pool:
        if args.precheck:
            matched,replayed=implementation_checks(pool,None)
            print(f'Precheck passed: {len(matched)} reference trajectories at L=2 and '
                  f'{replayed} Experiment A trajectories after {time.monotonic()-t0:.1f}s')
            return
        if args.reference is None:
            raise SystemExit('--out needs --reference')
        reference=args.reference.read_bytes()
        dest=args.out
        dest.mkdir(exist_ok=False,parents=True)
        (dest/'python_reference.json').write_bytes(reference)
        matched,replayed=implementation_checks(pool,dest/'python_reference.json')
        print(f'Implementation checks passed: {len(matched)} reference and {replayed} '
              f'Experiment A trajectories after {time.monotonic()-t0:.1f}s',flush=True)
        save(dest/'parity.json',dict(source_sha256=sources,plan_sha256=plan,rows=matched,
                                     experiment_a_trajectories_reproduced=replayed))
        pending=[pool.submit(simulate,i) for i in range(40)]
        for n,job in enumerate(concurrent.futures.as_completed(pending),1):
            data=job.result()
            save(dest/f"world_{data['index']:02d}.json",data)
            print(f'C {n*16}/640 after {time.monotonic()-t0:.1f}s',flush=True)
    check(dest)

if __name__=='__main__':
    main()
