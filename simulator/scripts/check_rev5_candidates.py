import copy
from dataclasses import replace
from pathlib import Path
import tempfile, sys, subprocess
import numpy as np
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
if not (HERE/'validation_native.cpp').exists():
    HERE=Path.cwd()/'scripts'
sys.path.insert(0,str(HERE))
from validation_worlds import world
from gtnq.interdomain import pathlet, ledger, routing, install
from gtnq.qos import loss_to_cost

CODE = r"""
#include <iomanip>
int main(){
    ios::sync_with_stdio(false);
    cout << setprecision(17);
    string level; cin>>level;
    int n; Domains ds; Ads old;
    for(int i=0;i<D;i++){
        auto& d=ds[i]; d.offset=i*N;
        cin>>n; d.border.resize(4);
        for(int& x:d.border) cin>>x;
        d.edges.resize(n); d.adj.resize(N);
        for(int j=0;j<n;j++){
            auto& e=d.edges[j]; cin>>e.u>>e.v>>e.delay>>e.free>>e.loss;
            e.cost=lc(e.loss); d.adj[e.u].push_back(j);
        }
        old[i]= advertise(d,level);
        for (auto& p:old[i]) cout<<"E "<<i<<" "<<p.u<<" "<<p.v<<" "<<p.variant<<" "<<p.delay<<" "<<p.bw<<" "<<p.loss<<"\n";
        for(auto& e:d.edges) cin>>e.free;
        auto cur=advertise(d,level);
        cout<<"D "<<i<<" "<<drift(old[i],cur,0.25)<<"\n";
    }
    cin>>n;
    vector<Edge> peer(n);
    for(auto& e:peer) {
        cin>>e.u>>e.v>>e.delay>>e.free>>e.loss; e.cost=lc(e.loss);
    }
    int k; cin>>k;
    for(int idx=0;idx<k;idx++){
        Request r; int m; bool aware;
        cin>>r.s>>r.t>>r.need>>r.dmax>>r.cmax>>m>>aware;
        assert(cin);
        auto routes=search(ds,peer,old,r,m,aware);
        cout<<"L "<<routes.size()<<"\n";
        for(auto& cand:routes){
            Active a{0.,r.need,{}};
            bool ok=attempt(ds,peer,cand,r,a);
            cout<<"C "<<ok<<" "<<cand.delay<<" "<<cand.hops.size()<<"\n";
            for(auto& h:cand.hops) cout<<"H "<<h.u<<" "<<h.v<<" "<<h.link<<" "<<h.delay<<" "<<h.bw<<" "<<h.cost<<"\n";
            if(ok) {
                array<bool,D> changed{};
                a.apply(ds,peer,changed,-1);
                for(auto [d,j]:a.held){
                    if(d>=0) assert(ds[d].edges[j].free>=0 && ds[d].edges[j^1].free>=0);
                    else assert(peer[j].free>=0);
                }
                a.apply(ds,peer,changed,1);
            }
        }
    }
}
"""

LEVELS={'elig':('mesh_eligible',1),'wide':('mesh_widest',1),
        'p2':('pathlet',2),'p3':('pathlet',3),'fastwide':('fastwide',2)}


def run(exe):
    rng=np.random.default_rng(623021)
    totals=dict(ads=0,drift_checks=0,lists=0,candidates=0,hops=0,ok=0,empty=0,saturated=0,longest=0)
    for case in range(6):
        pilot = case % 5
        net,offers,_,_=world('pilot',pilot,'mixed')
        if case == 5:
            net.links.extend([copy.deepcopy(net.links[0]) for _ in range(70)])
        prior=copy.deepcopy(net)
        for d0,d1 in zip(prior.domains,net.domains):
            g=d0.graph
            f0=g.edge_attr[::2,1].copy()
            sel=rng.random(len(f0))<.12*pilot
            f0[sel]=rng.choice([0.,10.,20.,30.,40.,80.,100.],sel.sum())
            f1=f0.copy()
            sel=rng.random(len(f0))<.06*pilot
            f1[sel]=rng.choice([0.,10.,20.,30.,40.,80.,100.],sel.sum())
            d0.graph.edge_attr[:,3]=np.repeat(f0,2)
            d1.graph.edge_attr[:,3]=np.repeat(f1,2)
        for p in net.links:
            if rng.random()<.045*pilot:
                p.free=float(rng.choice([0,10,20,40]))
        req=[]
        for i in range(12):
            r=offers[500+i]
            if i==0:
                a=net.links[0]
                r=replace(r,src=net.to_global(a.a_domain,a.a_node),dst=net.to_global(a.b_domain,a.b_node))
            if i==1:
                r=replace(r,qos=replace(r.qos,l_max=.01))
            lim=(300.,200.,150.,100.)[(i+pilot)%4]
            r=replace(r,qos=replace(r.qos,d_max=lim))
            for cap in (8,64):
                for aware in (False,True):
                    req.append((r,cap,aware))
        for kind,(level,q) in LEVELS.items():
            pub=ledger.Publisher(net,ledger.AdvertisementPolicy(level=level,q=q,trigger=.25,trigger_mode='drift_symmetric'))
            data=[kind]
            view={}
            def emit(*v):data.append(' '.join(map(str,v)))
            for a,b in zip(prior.domains,net.domains):
                old=pathlet.advertise(a,seq=0,level=level,q=q,beta=20.)
                view[a.index]=SimpleNamespace(adv=old)
                pub._last_true_adv[a.index]=old
                emit(a.graph.num_edges, *a.border)
                for (u,v),(dd,cap,ll,bw) in zip(a.graph.edge_index.T.tolist(),a.graph.edge_attr.tolist()):
                    emit(u,v,dd,bw,ll)
                emit(*b.graph.edge_attr[:,3])
            emit(len(net.links))
            for e in net.links:
                emit(net.to_global(e.a_domain,e.a_node),net.to_global(e.b_domain,e.b_node),e.delay_ms,e.free,e.loss)
            emit(len(req))
            for r,cap,aware in req:
                emit(r.src,r.dst,r.b_min,r.d_max,loss_to_cost(r.l_max),cap,int(aware))
            lines=subprocess.check_output([str(exe)],input='\n'.join(data)+'\n',text=True).splitlines()
            it=iter(lines)
            def check(label,*values):
                row=next(it).split()
                if label!=row[0] or tuple(map(float,row[1:]))!=values:
                    raise ValueError((pilot,kind,row,label,values))
            for d in net.domains:
                for p in view[d.index].adv.pathlets:
                    check('E',d.index,p.u,p.v,p.variant,p.delay_ms,p.bandwidth,p.loss)
                    totals['ads']+=1
                check('D',d.index,int(pub._drifted(d)[0]))
                totals['drift_checks']+=1
            vg=routing.ViewGraph(net,view)
            for r,cap,aware in req:
                routes=routing.enumerate_routes(net,vg,r,k=cap,bandwidth_dominance=aware)
                check('L',len(routes))
                totals['lists']+=1
                totals['empty']+=not routes
                totals['saturated']+=len(routes)==cap
                totals['longest']=max(totals['longest'], len(routes))
                for cand in routes:
                    trial=install.attempt(net,cand,r)
                    if trial.ok:
                        install.release(net,trial.installed)
                    check('C',int(trial.ok),cand.advertised_delay,len(cand.hops))
                    totals['candidates']+=1
                    totals['ok']+=int(trial.ok)
                    for h in cand.hops:
                        check('H',h.u_global,h.v_global,h.link_index,h.delay_ms,h.bandwidth,loss_to_cost(h.loss))
                        totals['hops']+=1
            assert next(it,None) is None
        print('snapshot',case,'cumulative',totals,flush=True)
    assert totals['longest'] == 64 and totals['ok'] < totals['candidates']
    print('Exact agreement on pilot snapshots.',flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        src=Path(td)/'check.cpp'
        raw=(HERE/'validation_native.cpp').read_text()
        src.write_text(raw.split('int main(){')[0]+CODE)
        exe=Path(td)/'check'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math','-I',str(HERE),str(src),'-o',str(exe)],check=True)
        run(exe)
