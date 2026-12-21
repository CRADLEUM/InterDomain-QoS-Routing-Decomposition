import sys,os,types,json,functools
sys.path[:0]=['scripts','.']
import run_paperb_rev4 as rv
import gtnq.interdomain.experiment as e
from gtnq.interdomain import ledger as L, baselines as B, routing as R, install as I
import numpy as np
from collections import Counter
from dataclasses import replace
def audit(seed,tag):
  policy=L.AdvertisementPolicy(period=40,trigger=.25,trigger_mode='drift_symmetric',commit_latency=2,level=rv.SUMMARY_TAGS[tag][0],q=rv.SUMMARY_TAGS[tag][1],stagger=True,period_spread=.3)
  cfg=e.RunConfig(spec=rv.rv.BASE_SPEC, graph_cfg=rv.rv.load_link_cfg(),policy=policy,n_requests=2000,warmup_requests=400,k=64,max_attempts=3,bandwidth_dominance=True)
  net=e.build_internetwork(cfg.spec,np.random.default_rng(seed),cfg.graph_cfg)
  pub=L.Publisher(net,cfg.policy,rng=np.random.default_rng(seed+30000))
  old=pub._advertise
  cache={}
  def cached(domain,seq):
    ix=domain.index
    key=domain.graph.edge_attr.tobytes()
    if ix not in cache or cache[ix][0]!=key:cache[ix]=(key,old(domain,-1))
    obj=cache[ix][1]
    if seq==-1:return obj
    return replace(obj,seq=seq,pathlets=[replace(p,seq=seq) for p in obj.pathlets])
  pub._advertise=cached
  pub.bootstrap(0.)
  reqs=e.make_requests(net,cfg,np.random.default_rng(seed+10000))
  doms=[d.index for d in net.domains]
  hist=Counter()
  live=[]
  example=None
  for req in reqs:
    now=req.arrival
    if req.idx==400:pub.start_window()
    for expiry,inst in live:
      if expiry<=now:I.release(net,inst)
    live=[x for x in live if x[0]>now]
    pub.step(now)
    view=pub.ledger.view(now,doms)
    vg=R.ViewGraph(net,view)
    opts=dict(bandwidth_dominance=True)
    chosen=R.enumerate_routes(net,vg,req,k=64,**opts)
    if req.idx>=400 and len(chosen)>8:
      short=R.enumerate_routes(net,vg,req,k=8,**opts)
      hist['over8']+=1
      if short[0]!=chosen[0]:hist['diff1']+=1
      if short[:3]!=chosen[:3]:
        hist['diff3']+=1
        if example is None:example=(req.idx, [x.advertised_delay for x in short[:3]], [x.advertised_delay for x in chosen[:3]])
    out=I.serve(net,chosen,req,max_attempts=3,mode=cfg.installer,crossing=pub.crossing)
    if out.admitted:live.append((now+req.duration,out.installed))
    if req.idx>=400:
      hist['admitted']+=out.admitted
      hist['setup_failures']+=out.first_attempt_failed
      hist['attempts_total']+=out.attempts
      hist['attempted']+=out.attempts>0
  hist['pub_bytes']=pub.window_bytes_count
  key=f"s3|{tag}|M64|R3|advertised_shortest"
  saved=json.load(open("runs/paperb_rev4/a04_study3_aware/study3_budgets_aware.json"))['results'][key][seed-70000]
  for k in ['admitted','setup_failures','attempts_total','attempted','pub_bytes']:
    assert saved[k]==hist[k],(k,saved[k],hist[k])
  return (seed,tag,dict(hist),example)
if __name__=='__main__':
 import multiprocessing
 with multiprocessing.get_context('fork').Pool(4) as p:
  for row in p.starmap(audit,[(k,'node') for k in range(70000,70020)]):print(row, flush=True)
