from types import SimpleNamespace as NS
import sys
sys.path.insert(0,'.')
from gtnq.interdomain.routing import Hop, enumerate_routes
net=NS(domains=[NS(border=[0]),NS(border=[0,1,2]),NS(border=[0])],
       to_global=lambda d,l:d*10+l,to_local=lambda n:divmod(n,10))
req=NS(src=0,dst=20,b_min=20.,l_max=.05,d_max=100.)
def run(prefix,crossings,aware,cap=8,separate=False):
    adj={0:[],11:[Hop('interdomain',1,11,20,1.,100.,0.,link_index=3)]}
    for i,(delay,width) in enumerate(crossings):
        start=10+2*i if separate else 10
        if separate or i==0:
            adj[0].append(Hop('interdomain',0,0,start,.5,prefix,0.,link_index=i))
        adj.setdefault(start,[]).append(Hop('pathlet',1,start,11,delay,width,0.,seq=1,variant=0 if separate else i))
    vg=NS(neighbours=lambda n:adj.get(n,[]))
    paths=enumerate_routes(net,vg,req,k=cap,bandwidth_dominance=aware)
    return [(r.advertised_delay,r.advertised_bandwidth,[(h.u_global,h.variant) for h in r.hops if h.kind=='pathlet']) for r in paths]
def check(label,n,*a,**kw):
    v=run(*a,**kw)
    print(label,v)
    assert len(v)==n
    return v
alternatives=[(1.,20.),(2.,40.)]
check('2D: later, wider option removed',1,40.,alternatives,False)
check('3D: wider alternative survives',2,40.,alternatives,True)
check('3D: incoming bottleneck erases width benefit',1,20.,alternatives,True)
check('3D: M=1 stops before a second completion',1,40.,alternatives,True,cap=1)
assert check('2D: equal delay and loss, wide enqueued first',1,40.,[(1.,40.),(1.,20.)],False)[0][1]==40
assert check('2D: equal delay and loss, narrow enqueued first',1,40.,[(1.,20.),(1.,40.)],False)[0][1]==20
check('3D: one entry per pair, unchanged eligibility, before',2,100.,[(.5,80.),(1.5,100.)],True,separate=True)
check('3D: one entry per pair, unchanged eligibility, after',1,100.,[(.5,100.),(1.5,100.)],True,separate=True)
print('Eight visible-graph checks passed.')
