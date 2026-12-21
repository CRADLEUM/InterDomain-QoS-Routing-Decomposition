from shadow import *
from functools import lru_cache
def simulate(seed,tag,aware=True,compare=False):
    level,q=rv.SUMMARY_TAGS[tag]
    pol=ledger.AdvertisementPolicy(period=40.,trigger=.25,trigger_mode='drift_symmetric',commit_latency=2.,level=level,q=q,stagger=True,period_spread=.3)
    cfg=ex.RunConfig(spec=rv.rv.BASE_SPEC,graph_cfg=rv.rv.load_link_cfg(),policy=pol,n_requests=2000,warmup_requests=400,k=8,max_attempts=1,bandwidth_dominance=aware)
    net=ex.build_internetwork(cfg.spec,np.random.default_rng(seed),cfg.graph_cfg)
    pub=ledger.Publisher(net,pol,rng=np.random.default_rng(seed+30000))
    old=pub._advertise
    @lru_cache(maxsize=512)
    def encoded(i,attrs): return old(net.domains[i],-1)
    def cached(domain,seq):
        adv=encoded(domain.index,domain.graph.edge_attr.tobytes())
        if seq==-1:return adv
        return replace(adv,seq=seq,pathlets=[replace(p,seq=seq) for p in adv.pathlets])
    pub._advertise=cached
    pub.bootstrap(0.)
    reqs=ex.make_requests(net,cfg,np.random.default_rng(seed+10000))
    doms=[d.index for d in net.domains]
    tally=Counter(); live=[]; diff=None
    for req in reqs:
        now=req.arrival
        if req.idx==400:pub.start_window()
        for expiry,inst in live:
            if expiry<=now:install.release(net,inst)
        live=[x for x in live if x[0]>now]
        pub.step(now)
        view=pub.ledger.view(now,doms)
        vg=routing.ViewGraph(net,view)
        a=routing.enumerate_routes(net,vg,req,k=8,bandwidth_dominance=aware)
        if compare and diff is None:
            b=routing.enumerate_routes(net,vg,req,k=8,bandwidth_dominance=False)
            if a[:1]!=b[:1]:diff=req.idx
        real=install.serve(net,a,req,max_attempts=1,mode=cfg.installer,crossing=pub.crossing)
        if real.admitted:live.append((now+req.duration,real.installed))
        if req.idx<400:continue
        tally['offered']+=1
        tally['admitted']+=real.admitted
        tally['blocked']+=not real.admitted
        tally['attempted']+=bool(a)
        tally['no_candidate']+=not a
        tally['setup_exhausted']+=bool(a) and not real.admitted
        tally['setup_failures']+=real.first_attempt_failed
        tally['attempts_total']+=real.attempts
        tally['crankback_installs']+=real.chosen_index>0
    tally['pub_bytes']=pub.window_bytes_count
    assert tally['offered']==1600 and tally['blocked']==tally['setup_failures']+tally['no_candidate']
    assert tally['attempts_total']==tally['attempted'] and tally['crankback_installs']==0
    encoded.cache_clear()
    return dict(tally),diff
def worker(job):
    seed,tag=job
    r,diff=simulate(seed,tag,True,tag=='pathlet3')
    vals={'seed':seed,'tag':tag,'3D':r}
    if tag=='pathlet3':
        vals['first_changed_index_including_warmup']=diff
        vals['2D']=r if diff is None else simulate(seed,tag,False,False)[0]
    return vals
if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=False)
    jobs=[(s,t) for t in ['pathlet3','mesh_widest'] for s in range(70000,70020)]
    t=time.monotonic()
    with multiprocessing.get_context('fork').Pool(int(sys.argv[2]) if len(sys.argv)>2 else 4) as pool:
        for row in pool.imap_unordered(worker,jobs):
            (dest/(row['tag']+'_'+str(row['seed'])+'.json')).write_text(json.dumps(row,indent=1))
            print(row['tag'],row['seed'],round(time.monotonic()-t,2),row.get('first_changed_index_including_warmup'),flush=True)
