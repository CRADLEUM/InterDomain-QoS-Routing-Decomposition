from types import SimpleNamespace
import sys
sys.path.insert(0,'.')
from gtnq.graph import SparseGraph
from gtnq.interdomain.internetwork import Domain, Internetwork, InterDomainLink
from gtnq.interdomain.ledger import Publisher, AdvertisementPolicy
from gtnq.interdomain.routing import ViewGraph, enumerate_routes
from gtnq.interdomain.install import serve,release
def example(prefix):
    middle=SparseGraph.from_links(3,[(0,1,1,100,0),(0,2,1,100,0),(2,1,1,100,0)])
    middle.reserve([0],80)
    middle.reserve([2,4],60)
    def end():return SparseGraph.from_links(2,[(0,1,1.,100.,0.)])
    net=Internetwork([Domain(0,end(),[0],0),Domain(1,middle,[0,1],2),Domain(2,end(),[0],5)],
           [InterDomainLink(0,0,1,0,1,100,0,free=prefix),InterDomainLink(1,1,2,0,1,100,0)])
    pub=Publisher(net,AdvertisementPolicy(level='pathlet',q=3,commit_latency=2.))
    pub.bootstrap(0.)
    middle.reserve([0],20)
    req=SimpleNamespace(src=0,dst=5,b_min=20.,bandwidth=20.,d_max=10.,l_max=.05)
    vg=ViewGraph(net,pub.ledger.view(1.,[0,1,2]))
    assert [(h.delay_ms,h.bandwidth) for h in vg.neighbours(2) if h.kind=='pathlet']==[(1.,20.),(2.,40.)]
    for aware in [False,True]:
        routes=enumerate_routes(net,vg,req,k=8,bandwidth_dominance=aware)
        assert len(routes)==1+int(aware and prefix==40)
        for mode in ['per_domain_promise','end_to_end','advertised_path']:
            pre=net.total_free()
            out=serve(net,routes,req,max_attempts=3,mode=mode,crossing=pub.crossing)
            print(prefix,'3D' if aware else '2D',len(routes),mode,'admitted' if out.admitted else 'blocked',out.attempts,out.causes)
            assert out.admitted==(mode=='end_to_end' or (aware and prefix==40))
            if out.admitted:release(net,out.installed)
            assert pre==net.total_free()
for prefix in (40,20):example(prefix)
