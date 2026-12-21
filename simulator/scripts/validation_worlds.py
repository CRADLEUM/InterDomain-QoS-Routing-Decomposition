import sys
import json
import hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_paperb_rev2 as old
from gtnq.interdomain.internetwork import build_internetwork
from gtnq.qos import QoSClass, Request

MASTER = 12044820261221
STUDY = {'pilot':0,'A':1,'B':2}

class Streams:
    def __init__(self, interior, peer):
        self.interior = interior
        self.peer = peer

    def __getattr__(self, name):
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not build_internetwork.__code__:
            frame = frame.f_back
        if frame is None:
            raise ValueError("unexpected random source")
        return getattr(self.peer if 'links' in frame.f_locals else self.interior,name)

def digest(x):
    raw=json.dumps(x,sort_keys=True,separators=(',',':'),default=lambda v:v.item()).encode()
    return hashlib.sha256(raw).hexdigest()

def world(study, index, demand='uniform', delay=300):
    if demand not in ('uniform','mixed') or not 0 <= index < [5,40,20][STUDY[study]]:
        raise ValueError((study,index,demand))
    ss=np.random.SeedSequence([MASTER,STUDY[study],int(index)])
    ir,peer,endpts,arrivals,holds,sizes,pub=[np.random.default_rng(s) for s in ss.spawn(7)]
    before=(digest(ir.bit_generator.state),digest(peer.bit_generator.state))
    net=build_internetwork(old.BASE_SPEC,Streams(ir,peer),old.load_link_cfg())
    assert before[0]!=digest(ir.bit_generator.state) and before[1]!=digest(peer.bit_generator.state)
    top=digest([[(d.border,d.graph.edge_index.tolist(),d.graph.edge_attr.tolist()) for d in net.domains],
                [vars(l) for l in net.links]])
    offers=[]
    t=0.
    qos=QoSClass(name='interdomain',d_max=float(delay),b_min=10.,l_max=.05)
    for i in range(2000):
        t+=float(arrivals.exponential(1.))
        a,b=map(int,endpts.choice(net.n_domains,2,replace=False))
        src=net.to_global(a,int(endpts.integers(net.domains[a].n)))
        dst=net.to_global(b,int(endpts.integers(net.domains[b].n)))
        u=sizes.random()
        bw=20. if demand=='uniform' else (10. if u<.4 else (20. if u<.8 else 40.))
        offers.append(Request(idx=i,src=src,dst=dst,qos=qos,bandwidth=bw,arrival=t,
                              duration=float(holds.exponential(60.))))
    hashes={'topology':top, 'traffic':digest([(r.src,r.dst,r.arrival,r.duration) for r in offers]),
            'bandwidth':digest([r.bandwidth for r in offers]), 'timer':digest(pub.bit_generator.state)}
    return net,offers,pub,hashes

if __name__=='__main__':
    x=world('pilot',0)
    y=world('pilot',0,'mixed',100)
    assert all(x[3][k]==y[3][k] for k in ['topology','traffic','timer'])
    assert x[3]['bandwidth']!=y[3]['bandwidth']
    print(x[3],len(x[0].links),len(x[1]))
