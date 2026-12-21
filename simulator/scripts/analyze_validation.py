import argparse, csv, io, json, hashlib, itertools, math, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import bootstrap

ROOT=Path(__file__).resolve().parents[1]/'runs/paperb_rev5'
SEED=20261221
TAGS=('wide','elig','p2','fastwide','p3')
DIMS=(('uniform','mixed'),(600,1800),(100,150,200,300))
OUTCOMES='offered admitted blocked no_candidate setup_exhausted attempted attempts_total setup_failures'.split()
def check(r,R=3):
    n=r['offered']
    assert n>0 and all(isinstance(r[k],int) and r[k]>=0 for k in OUTCOMES), r
    assert n==r['admitted']+r['blocked']==r['attempted']+r['no_candidate']
    assert r['blocked']==r['no_candidate']+r['setup_exhausted']
    assert r['setup_exhausted']<=r['setup_failures']<=r['attempted']
    assert r['attempted']+r['setup_failures']-r['setup_exhausted']<=r['attempts_total']<=r['attempted']+(R-1)*r['setup_failures']
    if 'denied_bt' in r: assert 0<=r['denied_bt']<=r['requested_bt'] and r['requested_bt']>0
    if 'pub_bytes' in r: assert r['pub_bytes']>0 and r['pub_bytes']%32==0

def load():
    assert hashlib.sha256((ROOT/'PLAN.md').read_bytes()).hexdigest()==(ROOT/'PLAN.sha256').read_text().split()[0]
    a,b={},{}
    seen=defaultdict(set)
    def register(d):
        for k in ('topology','traffic','timer'):
            assert len(d[k])==64 and d[k] not in seen[k]
            seen[k].add(d[k])
    for f in sorted((ROOT/'A').glob('world_*.json')):
        raw=json.loads(f.read_text())
        if not isinstance(raw,dict) or 'rows' not in raw: continue
        i=raw['index']
        register(raw['inputs'])
        assert len(raw['rows'])==16
        for r in raw['rows']:
            k=(r['summary'],r['search'],r['M'],r['R'],i)
            check(r,r['R'])
            assert r['offered']==1600 and k not in a
            a[k]=r
    assert set(a)==set(itertools.product(('wide','p3'),('2D','3D'),(8,64),(1,3),range(40)))
    for i in range(20):
        rows=json.loads((ROOT/'B'/f'{i:02}.json').read_text())
        assert len(rows)==80
        register(rows[0]['inputs'])
        fingerprint={}
        offered={}
        for r in rows:
            assert r['world']==i and r['offered']==1600
            check(r)
            d,t,h,s=(r[k] for k in ('demand','budget_kib','delay','summary'))
            assert all(r['inputs'][k]==rows[0]['inputs'][k] for k in ('topology','traffic','timer'))
            assert r['inputs']==fingerprint.setdefault(d,r['inputs'])
            k=(d,t,h,s,i)
            assert k not in b
            b[k]=r
            z=r['budget']
            assert len(z['spent'])==len(z['warm_bytes'])==12
            assert max(z['spent'])<=t*1024//12 and max(z['warm_bytes'])<=t*1024//48
            assert sum(z['spent'])==r['pub_bytes']
            classes=r['by_class']
            assert set(classes)==({'20'} if d=='uniform' else {'10','20','40'})
            for c,x in classes.items():
                check(x)
                pair=x['offered'],x['requested_bt']
                assert pair==offered.setdefault((d,c),pair)
            for col in OUTCOMES+['requested_bt','denied_bt']:
                assert math.isclose(sum(u[col] for u in classes.values()),r[col],rel_tol=1e-11)
        assert fingerprint['mixed']['bandwidth']!=fingerprint['uniform']['bandwidth']
    assert set(b)==set(itertools.product(*DIMS,TAGS,range(20)))
    return a,b

def summarize(rs):
    def ratio(n,d='offered'):
        return 100*float(np.mean([v[n]/v[d] for v in rs]))
    vals=dict(worlds=len(rs),**{k:sum(v[k] for v in rs) for k in OUTCOMES},
              blocking_pct=ratio('blocked'),no_candidate_pct=ratio('no_candidate'),
              exhausted_pct=ratio('setup_exhausted'),attempts_per_offer=ratio('attempts_total')/100,
              first_fail_pct=ratio('setup_failures','attempted'))
    if 'requested_bt' in rs[0]:
        vals.update(denied_pct=ratio('denied_bt','requested_bt'),
                    requested_bt=sum(r['requested_bt'] for r in rs),denied_bt=sum(r['denied_bt'] for r in rs))
    if 'pub_bytes' in rs[0]:
        vals.update(mean_KiB=float(np.mean([v['pub_bytes']/1024 for v in rs])))
    if 'budget' in rs[0]:
        for field in ('skipped_timer','skipped_drift','blocked_by_quota'):
            vals['mean_'+field]=float(np.mean([np.sum(r['budget'][field]) for r in rs]))
        vals['mean_updates']=float(np.mean([r['pub_period_updates']+r['pub_trigger_updates'] for r in rs]))
    return vals

def pvalue(x):
    target=abs(x.sum())
    if len(x)==40:
        g=np.random.default_rng(SEED)
        hits=1
        for start in range(0,199999,10000):
            signs=2*g.integers(2,size=(min(10000,199999-start),40),dtype=np.int8)-1
            hits+=int((np.abs(signs@x)>=target).sum())
        return hits/200000
    assert len(x)==20
    mask=2*((np.arange(1024)[:,None]>>np.arange(10))&1)-1
    return float(np.mean(np.abs((mask@x[:10])[:,None]+(mask@x[10:])[None,:])>=target))

def contrast(x,test=False):
    vals=x/16.
    if np.ptp(vals)==0: lo=hi=vals[0]
    else:
        lo,hi=bootstrap((vals,),np.mean,method='BCa',batch=5000,n_resamples=200000,
                        confidence_level=.95,rng=np.random.default_rng(SEED)).confidence_interval
    return dict(mean_pp=vals.mean(),low=lo,high=hi,constant=bool(np.ptp(vals)==0),
                positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()),
                min_pp=vals.min(),max_pp=vals.max(),p=pvalue(x) if test else '')
def csvtext(rows):
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return f.getvalue()
def results(a,b):
    A=[]; contrasts=[]; B=[]; C=[]; D=[]
    def va(s,j,m,r):
        return np.array([a[s,j,m,r,i]['blocked'] for i in range(40)])
    for m,j,r,s in itertools.product((8,64),('3D','2D'),(1,3),('wide','p3')):
        rs=[a[s,j,m,r,i] for i in range(40)]
        A.append(dict(M=m,search=j,R=r,summary=s,**summarize(rs)))
    for m in (8,64):
        g={r:va('p3','3D',m,r)-va('wide','3D',m,r) for r in (1,3)}
        e={r:va('p3','2D',m,r)-va('p3','3D',m,r) for r in (1,3)}
        for key,x in [('g1',g[1]),('g3',g[3]),('g1-g3',g[1]-g[3]),('s1',e[1]),('s3',e[3]),('s3-s1',e[3]-e[1])]:
            contrasts.append(dict(M=m,contrast=key,**contrast(x,m==8 and '-' in key)))
    changes=[dict(summary=s,search=j,R=r,**contrast(va(s,j,64,r)-va(s,j,8,r)))
             for s,j,r in itertools.product(('wide','p3'),('3D','2D'),(1,3))]
    for d,t,h in itertools.product(*DIMS):
        setting=dict(demand=d,budget_kib=t,delay=h)
        for s in TAGS:
            rs=[b[d,t,h,s,i] for i in range(20)]
            B.append(dict(**setting,summary=s,**summarize(rs)))
            for c in sorted(rs[0]['by_class']):
                C.append(dict(**setting,summary=s,bw=c,**summarize([v['by_class'][c] for v in rs])))
        for s in ('wide','elig'):
            x=np.array([b[d,t,h,s,i]['blocked']-b[d,t,h,'p3',i]['blocked'] for i in range(20)])
            D.append(dict(**setting,comparator=s,**contrast(x,True)))
    biggest=0.
    for i,r in enumerate(sorted(D,key=lambda x:x['p'])):
        biggest=max(biggest,min(1.,(len(D)-i)*r['p']))
        r['p_holm']=biggest
    return {k:csvtext(v) for k,v in [('A_cells',A),('A_contrasts',contrasts),('A_M64_minus_M8',changes),
                                    ('B_cells',B),('B_classes',C),('B_contrasts',D)]}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true',help='Create/regenerate the six output CSVs.')
    args=ap.parse_args()
    a,b=load()
    out=ROOT/'analysis'
    if args.write: out.mkdir(exist_ok=True)
    for k,v in results(a,b).items():
        p=out/(k+'.csv')
        if args.write: p.write_text(v)
        assert p.read_text()==v, p
    print('Verified A (640 trajectories) and B (1,600 trajectories), 60 independent input sets, paired contrasts, 32 Holm tests and 6 CSV files.')
if __name__=='__main__': main()
