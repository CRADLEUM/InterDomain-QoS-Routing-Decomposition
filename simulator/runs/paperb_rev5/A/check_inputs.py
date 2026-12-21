from collections import Counter
from pathlib import Path
import sys
import numpy as np
sys.path[:0]=[str(Path.cwd()/'scripts'),str(Path.cwd())]
from validation_worlds import world, digest
from gtnq.interdomain.internetwork import InterDomainLink, _pick_border
from gtnq.interdomain.internetwork import build_graph
from run_paperb_rev2 import load_link_cfg

def audit(study,index):
    net,offers,clock,h=world(study,index)
    seed=np.random.SeedSequence([12044820261221,1 if study=='A' else 2,index])
    ir,peer,ends,times,durations,demands,timer=map(np.random.default_rng,seed.spawn(7))
    cfg=load_link_cfg()
    border=[]
    for i in range(12):
        graph=build_graph(dict(kind='waxman',n=30,beta=.25,name='dom'+str(i)),ir,cfg)
        b=_pick_border(graph,4,ir)
        border.append(b)
        assert np.array_equal(net.domains[i].graph.edge_index,graph.edge_index)
        assert np.array_equal(net.domains[i].graph.edge_attr,graph.edge_attr)
        assert b==net.domains[i].border
    edges=[]; used=[set() for _ in range(12)]
    def connect(i,j):
        a,b=[([m for m in border[k] if m not in used[k]] or border[k]) for k in (i,j)]
        u,v=int(a[peer.integers(len(a))]),int(b[peer.integers(len(b))])
        used[i].add(u);used[j].add(v)
        delay=peer.uniform(*cfg['delay_ms']);cap=cfg['capacities'][peer.integers(len(cfg['capacities']))]
        loss=peer.uniform(*cfg['loss'])
        edges.append(InterDomainLink(i,u,j,v,delay,cap,loss))
    for i in range(12): connect(i,(i+1)%12)
    for _ in range(8):
        i,j=int(peer.integers(12)),int(peer.integers(12))
        if (j-i)%12 not in (0,1,11): connect(i,j)
    assert edges==net.links
    assert timer.bit_generator.state==clock.bit_generator.state
    assert h['timer']==digest(timer.bit_generator.state)
    if study=='B':
        _,mixed,_,m=world(study,index,'mixed',100)
        assert all(m[k]==h[k] for k in ('timer','traffic','topology'))
    time=0.
    for j,r in enumerate(offers):
        s,t=ends.choice(12,size=2,replace=False)
        src=30*s+ends.integers(30); dst=30*t+ends.integers(30)
        time+=times.exponential(1.)
        duration=durations.exponential(60.)
        u=demands.random()
        assert (r.src,r.dst,r.arrival,r.duration,r.bandwidth,r.d_max)==(src,dst,time,duration,20.,300.)
        if study=='B':
            z=mixed[j]
            bw=10. if u<.4 else 20. if u<.8 else 40.
            assert (z.src,z.dst,z.arrival,z.duration,z.bandwidth,z.d_max)==(src,dst,time,duration,bw,100.)
    return len(edges)

if __name__=='__main__':
    for study,n in [('A',40),('B',20)]:
        counts=Counter(audit(study,i) for i in range(n))
        print(study, n, 'input sets verified. Peering links:',dict(sorted(counts.items())))
