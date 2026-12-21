import argparse
import concurrent.futures
from dataclasses import replace
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys

sys.path[:0]=[str(Path.cwd()/'scripts'),str(Path.cwd())]
from validation_a import compile_native,run_native
from validation_worlds import world, digest
from gtnq.interdomain import ledger, routing, install

PILOTS=[(0,'p3',True,3),(1,'wide',False,1)]

def compare(job):
    i,level,aware,attempts=job
    net,offers,rng,inputs=world('pilot',i)
    native=run_native(net,offers,rng,level,aware=aware,M=64,R=attempts)
    policy=ledger.AdvertisementPolicy(period=40.,trigger=.25,trigger_mode='drift_symmetric',
        commit_latency=2.,level='pathlet' if level=='p3' else 'mesh_widest',
        q=3,stagger=True,period_spread=.3)
    pub=ledger.Publisher(net,policy,rng=rng)
    original=pub._advertise
    @lru_cache(maxsize=512)
    def encode(domain_id, attributes):
        return original(net.domains[domain_id],-1)
    def cached(d,seq):
        raw=encode(d.index,d.graph.edge_attr.tobytes())
        if seq==-1: return raw
        return replace(raw,seq=seq,pathlets=[replace(p,seq=seq) for p in raw.pathlets])
    pub._advertise=cached
    pub.bootstrap(0.)
    active=[]
    events=[]
    for request in offers:
        if request.idx==400: pub.start_window()
        now=request.arrival
        for end,item in active:
            if end<=now: install.release(net,item)
        active=[(e,r) for e,r in active if e>now]
        pub.step(now)
        view=routing.ViewGraph(net,pub.ledger.view(now,range(12)))
        routes=routing.enumerate_routes(net,view,request,k=64,bandwidth_dominance=aware)
        z=install.serve(net,routes,request,max_attempts=attempts,mode='per_domain_promise',
                        crossing=pub.crossing)
        if z.admitted: active.append((now+request.duration,z.installed))
        if request.idx>=400: events.append([int(z.admitted),z.attempts])
    encode.cache_clear()
    assert native['events']==events and len(events)==1600
    assert native['pub_bytes']==pub.window_bytes_count
    assert native['pub_trigger_updates']==pub.window_trigger_count
    assert native['pub_period_updates']==pub.window_period_count
    return dict(pilot=i,summary=level,search='3D' if aware else '2D',M=64,R=attempts,
                inputs=inputs,events_sha256=digest(events),matched=len(events),
                pub_bytes=pub.window_bytes_count,pub_period_updates=pub.window_period_count,
                pub_trigger_updates=pub.window_trigger_count)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',type=Path)
    action.add_argument('--out',type=Path)
    args=parser.parse_args()
    compile_native()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('fork')) as ex:
        data=list(ex.map(compare,PILOTS))
    if args.check:
        assert data==json.loads(args.check.read_text())
    else:
        with args.out.open('x') as f:
            json.dump(data,f,indent=1,sort_keys=True)
            f.write('\n')
    print('M=64 pilots verified: all 3,200 scored event pairs plus both sets of publication counters.')
