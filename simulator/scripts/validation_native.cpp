



#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

constexpr int N = 30, D = 12;
constexpr double INF = numeric_limits<double>::infinity();
double lc(double loss){ return -log(max(1.-loss,1e-12)); }
struct Edge { int u,v; double delay,free,loss,cost; };
struct Domain { int offset; vector<int> border; vector<Edge> edges; vector<vector<int>> adj; };
struct Path { double delay=0,bw=-1,loss=0; vector<int> rows; };
struct Entry { int u,v,variant; double delay,bw,loss; };
using Ad = vector<Entry>;


double segment_sum(const Domain& d,const vector<int>& rows){
    size_t j=0; double x=0.;
    if(rows.size()>=8){
        double v[8]; for(;j<8;++j) v[j]=d.edges[rows[j]].delay;
        for(;j+8<=rows.size();j+=8)
            for(int b=0;b<8;b++) v[b]+=d.edges[rows[j+b]].delay;
        x=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
    }
    for(;j<rows.size();++j) x+=d.edges[rows[j]].delay;
    return x;
}






Path solve(const Domain& d,int u,int v,double need){
    if(u==v) return {0.,INF,0.,{}};
    using Key=tuple<double,double,int>;
    static thread_local vector<Key> heap;
    heap.clear();
    double best[N],cost[N]; int prev[N];
    fill_n(best,N,INF); best[u]=0.; cost[u]=0.;
    heap.emplace_back(0.,0.,u);
    while(!heap.empty()){
        pop_heap(heap.begin(),heap.end(),greater<Key>());
        auto [dd,cc,x]=heap.back(); heap.pop_back();
        if(dd!=best[x] || cc!=cost[x]) continue;
        if(x==v){
            Path p; p.bw=INF;
            for(int i=v;i!=u;i=d.edges[prev[i]].u) p.rows.push_back(prev[i]);
            reverse(p.rows.begin(),p.rows.end());
            p.delay=segment_sum(d,p.rows);
            double keep=1.;
            for(int j:p.rows){
                const auto& e=d.edges[j];
                p.bw=min(p.bw,e.free); keep*=1.-e.loss;
            }
            p.loss=1.-keep;
            return p;
        }
        for(int j:d.adj[x]){
            const auto& e=d.edges[j]; int y=e.v;
            if(e.free<need-1e-9) continue;
            double nd=dd+e.delay;
            if(nd>best[y]) continue;
            double nc=cc+e.cost;
            assert(nd!=best[y] || nc!=cost[y]);
            if(nd==best[y] && nc>=cost[y]) continue;
            best[y]=nd; cost[y]=nc; prev[y]=j;
            heap.emplace_back(nd,nc,y);
            push_heap(heap.begin(),heap.end(),greater<Key>());
        }
    }
    return {};
}

#include "validation_pub.hpp"

struct Request { int s,t; double now,duration,need,dmax,cmax; };
struct Hop { int u,v,link; double delay,bw,cost; };
struct State {
    double delay,cost,bw;
    int node,order,mask,prior;
    bool took;
    Hop hop;
};
struct Later {
    bool operator()(const State& a,const State& b) const {
        return tie(a.delay,a.cost,a.node,a.order)>tie(b.delay,b.cost,b.node,b.order);
    }
};
struct Candidate { double delay; vector<Hop> hops; };
using Domains=array<Domain,D>;
using Ads=array<Ad,D>;


struct Sum {
    double s=0,e=0;
    void add(double x){
        double t=s+x;
        e+=(abs(s)>=abs(x)) ? (s-t)+x : (x-t)+s;
        s=t;
    }
    double get()const { return s+e; }
};

vector<Candidate> search(const Domains& ds,const vector<Edge>& peer,
                         const Ads& view,const Request& r,int M,bool aware){
    int s=r.s/N,t=r.t/N; assert(s!=t);
    static thread_local array<vector<Hop>,D*N> out;
    for(auto& d:ds) for(int x:d.border) out[d.offset+x].clear();
    for(int i=0;i<D;i++) for(const auto& e:view[i]){
        int a=i*N+e.u,b=i*N+e.v;
        out[a].push_back({a,b,-1,e.delay,e.bw,lc(e.loss)});
    }
    for(int k=0;k<(int)peer.size();k++){
        const auto& e=peer[k];
        out[e.u].push_back({e.u,e.v,k,e.delay,e.free,e.cost});
        out[e.v].push_back({e.v,e.u,k,e.delay,e.free,e.cost});
    }
    static thread_local vector<State> heap,trace;
    heap.clear(); trace.clear();
    int order=0;
    for(int u:ds[s].border){
        auto z=solve(ds[s],r.s%N,u,r.need);
        if(z.bw<0) continue;
        Hop h{r.s,s*N+u,-1,z.delay,z.bw,lc(z.loss)};
        heap.push_back({z.delay,h.cost,z.bw,h.v,order++,1<<s,-1,false,h});
    }
    make_heap(heap.begin(),heap.end(),Later());
    struct Label { double delay,cost,bw; };
    unordered_map<int,vector<Label>> seen;
    vector<Candidate> found;
    while(!heap.empty() && (int)found.size()<M){
        pop_heap(heap.begin(),heap.end(),Later()); auto a=heap.back();heap.pop_back();
        int i=a.node/N;
        if(i==t){
            auto tail=solve(ds[t],a.node%N,r.t%N,r.need);
            if(tail.bw<0) continue;
            vector<Hop> h;
            h.push_back({a.node,r.t,-1,tail.delay,tail.bw,lc(tail.loss)});
            h.push_back(a.hop);
            for(int p=a.prior;p>=0;p=trace[p].prior) h.push_back(trace[p].hop);
            reverse(h.begin(),h.end());
            Sum d,c;
            for(auto& x:h) {d.add(x.delay); c.add(x.cost);}
            if(d.get()<=r.dmax+1e-12 && c.get()<=r.cmax+1e-12)
                found.push_back({d.get(),move(h)});
            continue;
        }
        auto& set=seen[((a.mask*D*N+a.node)*2)+int(a.took)];
        bool skip=false;
        for(auto& z:set)
            if(z.delay<=a.delay && z.cost<=a.cost && (!aware || z.bw>=a.bw)){
                skip=true;break;
            }
        if(skip) continue;
        set.push_back({a.delay,a.cost,a.bw});
        int prior=(int)trace.size();trace.push_back(a);
        for(auto& h:out[a.node]){
            if(h.bw<r.need-1e-9) continue;
            int m=a.mask;
            if(h.link<0){ if(i==s || a.took) continue; }
            else {

                int bit=1<<(h.v/N);
                if(m&bit || __builtin_popcount(unsigned(m))>=6) continue;
                m|=bit;
            }
            double d=a.delay+h.delay,c=a.cost+h.cost;
            if(d>r.dmax+1e-12 || c>r.cmax+1e-12) continue;
            heap.push_back({d,c,min(a.bw,h.bw),h.v,order++,m,prior,h.link<0,h});
            push_heap(heap.begin(),heap.end(),Later());
        }
    }
    stable_sort(found.begin(),found.end(),[](const auto& a,const auto& b){
        return a.delay<b.delay;
    });
    return found;
}

struct Active {
    double expiry,amount;
    vector<pair<int,int>> held;
    void apply(Domains& ds,vector<Edge>& peer,array<bool,D>& changed,int sign)const{
        for(auto [d,j]:held){
            if(d==-1) peer[j].free+=sign*amount;
            else {
                ds[d].edges[j].free+=sign*amount;
                ds[d].edges[j^1].free+=sign*amount;
                changed[d]=true;
            }
        }
    }
};



bool attempt(const Domains& ds,const vector<Edge>& peer,const Candidate& route,
             const Request& r,Active& reservation){
    double delay=0,cost=0;
    for(auto& h:route.hops){
        if(h.link>=0){
            if(peer[h.link].free<r.need-1e-9) return false;
            delay+=h.delay;cost+=h.cost;
            reservation.held.emplace_back(-1,h.link);
        }else{
            int i=h.u/N;
            auto p=solve(ds[i],h.u%N,h.v%N,r.need);
            if(p.bw<0) return false;

            double d=0;
            for(int row:p.rows){
                d+=ds[i].edges[row].delay;
                reservation.held.emplace_back(i,row);
            }
            if(d>(h.delay+1e-9)+1e-12) return false;
            delay+=p.delay;cost+=lc(p.loss);
        }
    }
    return delay<=r.dmax+1e-9 && cost<=r.cmax+1e-12;
}




bool drift(const Ad& prev,const Ad& cur,double threshold){
    if(prev.empty()) return true;
    for(auto& e:cur){
        double old=0;
        for(auto& a:prev)
            if(e.u==a.u && e.v==a.v && e.variant==a.variant){old=a.bw;break;}
        if(old>0 ? abs(old-e.bw)/old>threshold : e.bw>0) return true;
    }
    for(auto& a:prev) if(a.bw>0){
        bool match=false;
        for(auto& e:cur)
            if(e.u==a.u && e.v==a.v && e.variant==a.variant){match=true;break;}
        if(!match) return true;
    }
    return false;
}

int main(){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int M,R,rate; bool aware; double threshold; string level;
    cin>>level>>aware>>M>>R>>rate>>threshold;
    Domains ds;
    array<double,D> period,due;
    array<bool,D> changed{};
    Ads live,prev,view;
    array<deque<pair<double,Ad>>,D> pending;
    for(int i=0;i<D;i++){
        auto& d=ds[i];d.offset=i*N;
        int n;cin>>period[i]>>due[i]>>n;
        d.border.resize(4);for(int& b:d.border) cin>>b;
        d.edges.resize(n); d.adj.resize(N);
        for(int j=0;j<n;j++){
            auto& e=d.edges[j]; cin>>e.u>>e.v>>e.delay>>e.free>>e.loss;
            e.cost=lc(e.loss);
            assert(e.delay>0 && e.loss>=0 && e.cost*(N-1)<lc(1.-1e-12));
            assert(e.u>=0 && e.u<N && e.v>=0 && e.v<N);
            if(j%2) assert(e.u==d.edges[j-1].v && e.v==d.edges[j-1].u);
            d.adj[e.u].push_back(j);
        }
        live[i]=prev[i]=view[i]=advertise(d,level);
    }
    int links;cin>>links;
    vector<Edge> peer(links);for(auto& e:peer){
        cin>>e.u>>e.v>>e.delay>>e.free>>e.loss;e.cost=lc(e.loss);
        assert(e.u/N!=e.v/N);
    }
    Budget budget(rate);
    vector<Active> active;
    int timer=0,trigger=0,bytes=0;
    cout<<"{\"events\":[";
    for(int idx=0;idx<2000;idx++){
        Request r;
        cin>>r.s>>r.t>>r.now>>r.duration>>r.need>>r.dmax>>r.cmax;
        assert(cin && r.need>0);
        budget.step(idx);
        auto done=remove_if(active.begin(),active.end(),[&](const Active& a){
            if(a.expiry>r.now) return false;
            a.apply(ds,peer,changed,+1);return true;
        });
        active.erase(done,active.end());
        for(int i=0;i<D;i++){
            if(changed[i]){live[i]=advertise(ds[i],level);changed[i]=false;}
            bool periodic=r.now>=due[i]-1e-12;
            if(periodic || drift(prev[i],live[i],threshold)){
                int b=32+32*live[i].size();
                if(budget.pay(i,b,periodic)){
                    prev[i]=live[i]; due[i]=r.now+period[i];
                    pending[i].emplace_back(r.now+2.,live[i]);
                    if(idx>=400){bytes+=b; if(periodic) ++timer; else ++trigger;}
                }
            }
            while(!pending[i].empty() && pending[i].front().first<=r.now){
                view[i]=move(pending[i].front().second);
                pending[i].pop_front();
            }
        }
        auto candidates=search(ds,peer,view,r,M,aware);
        int count=0;bool admitted=false;
        for(const auto& c:candidates){
            if(count==R) break;
            count++;
            Active a{r.now+r.duration,r.need,{}};
            if(attempt(ds,peer,c,r,a)){
                a.apply(ds,peer,changed,-1);
                active.push_back(move(a));admitted=true;break;
            }
        }
        if(idx>=400){
            if(idx>400) cout<<',';
            cout<<'['<<int(admitted)<<','<<count<<']';
        }
    }
    cout<<"],\"pub_bytes\":"<<bytes<<",\"pub_period_updates\":"<<timer
        <<",\"pub_trigger_updates\":"<<trigger<<",\"budget\":";
    budget.dump(cout); cout<<"}\n";
}
