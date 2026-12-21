import sys, json, multiprocessing, os, time
from dataclasses import replace
from collections import Counter
from pathlib import Path
sys.path[:0]=[str(Path.cwd()/'scripts'),str(Path.cwd())]
import numpy as np
import run_paperb_rev4 as rv
from gtnq.interdomain import experiment as ex, ledger, routing, install
def signature(net):
    return tuple(d.graph.edge_attr.tobytes() for d in net.domains),tuple(l.free for l in net.links)
def skeleton(r):
    return tuple((h.kind,h.u_global,h.v_global,h.link_index) for h in r.hops)
def replay(seed):
    pol=ledger.AdvertisementPolicy(period=40.,trigger=.25,trigger_mode='drift_symmetric',commit_latency=2.,level='pathlet',q=3,stagger=True,period_spread=.3)
    cfg=ex.RunConfig(spec=rv.rv.BASE_SPEC,graph_cfg=rv.rv.load_link_cfg(),policy=pol,n_requests=2000,warmup_requests=400,k=8,max_attempts=3,bandwidth_dominance=True)
    net=ex.build_internetwork(cfg.spec,np.random.default_rng(seed),cfg.graph_cfg)
    pub=ledger.Publisher(net,pol,rng=np.random.default_rng(seed+30000))
    old=pub._advertise
    cache={}
    def cached(domain,seq):
        i=domain.index
        key=domain.graph.edge_attr.tobytes()
        if i not in cache or cache[i][0]!=key: cache[i]=(key,old(domain,-1))
        adv=cache[i][1]
        if seq==-1:return adv
        return replace(adv,seq=seq,pathlets=[replace(p,seq=seq) for p in adv.pathlets])
    pub._advertise=cached
    pub.bootstrap(0.)
    reqs=ex.make_requests(net,cfg,np.random.default_rng(seed+10000))
    doms=[d.index for d in net.domains]
    tally=Counter()
    live=[]
    events=[]
    for req in reqs:
        now=req.arrival
        if req.idx==400: pub.start_window()
        for expiry,inst in live:
            if expiry<=now:install.release(net,inst)
        live=[x for x in live if x[0]>now]
        pub.step(now)
        view=pub.ledger.view(now,doms)
        vg=routing.ViewGraph(net,view)
        a=routing.enumerate_routes(net,vg,req,k=8,bandwidth_dominance=True)
        if req.idx>=400:
            pre=signature(net)
            b=routing.enumerate_routes(net,vg,req,k=8,bandwidth_dominance=False)
            dry=install.serve(net,b,req,max_attempts=3,mode=cfg.installer,crossing=pub.crossing)
            if dry.admitted: install.release(net,dry.installed)
            assert pre==signature(net)
        liveout=install.serve(net,a,req,max_attempts=3,mode=cfg.installer,crossing=pub.crossing)
        if liveout.admitted:live.append((now+req.duration,liveout.installed))
        if req.idx<400: continue
        real=liveout
        tally['offered']+=1
        tally['admitted']+=real.admitted
        tally['attempted']+=bool(a)
        tally['no_candidate']+=not a
        tally['setup_exhausted']+=bool(a) and not real.admitted
        tally['setup_failures']+=real.first_attempt_failed
        tally['attempts_total']+=real.attempts
        tally['crankback_installs']+=real.chosen_index>0
        tally['empty_diff']+=bool(a)!=bool(b)
        tally['list_diff']+=a!=b
        tally['first_diff']+=a[:1]!=b[:1]
        tally['top3_diff']+=a[:3]!=b[:3]
        tally['shadow_admitted']+=dry.admitted
        tally['shadow_attempts']+=dry.attempts
        for cap in [1,2,3]:
            ra=0<=real.chosen_index<cap
            rb=0<=dry.chosen_index<cap
            tally[f'r{cap}_3Donly']+=ra and not rb
            tally[f'r{cap}_2Donly']+=rb and not ra
            tally[f'r{cap}_both']+=ra and rb
            tally[f'r{cap}_neither']+=not ra and not rb
        if real.admitted!=dry.admitted:
            winner,loser=(real,dry) if real.admitted else (dry,real)
            way='3D' if real.admitted else '2D'
            same=bool(a and b) and skeleton(winner.chosen_route)==skeleton(a[0] if real.admitted else b[0])
            reason=loser.causes[0] if loser.causes else 'no_candidate'
            tally[way+'only_same_border_sequence_as_own_first']+=same
            tally[way+'only_loser_first_'+reason]+=1
            events.append(dict(request_index=req.idx,only=way,successful_attempt=winner.chosen_index+1,same_border_sequence_as_own_first=same,loser_first=reason))
    tally['pub_bytes']=pub.window_bytes_count
    saved=json.loads(Path('runs/paperb_rev4/a01_study2_aware/study2_summaries_aware.json').read_text())['results']['s2|drift_symmetric|pathlet3|advertised_shortest'][seed-70000]
    for k in ['offered','admitted','attempted','no_candidate','setup_exhausted','setup_failures','attempts_total','crankback_installs','pub_bytes']:
        assert saved[k]==tally[k],(seed,k,saved[k],tally[k])
    return dict(seed=seed,counts=dict(tally),events=events)
if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=False)
    t=time.monotonic()
    with multiprocessing.get_context('fork').Pool(int(sys.argv[2]) if len(sys.argv)>2 else 3) as pool:
        for row in pool.imap_unordered(replay,range(70000,70020)):
            (dest/(str(row['seed'])+'.json')).write_text(json.dumps(row,indent=1))
            print(row['seed'],round(time.monotonic()-t,2),flush=True)
