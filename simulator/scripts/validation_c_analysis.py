import argparse, csv, hashlib, itertools, json
from pathlib import Path
import numpy as np
import analyze_validation as av

ROOT=av.ROOT
DATA=ROOT/'analysis'
PAPER=ROOT.parents[2]/'Elsevier-CompElecEng'
DELAYS=(0.0,0.5,2.0,10.0)
HOLD=60.

def load():
    assert hashlib.sha256((ROOT/'PLAN_C.md').read_bytes()).hexdigest()==(ROOT/'PLAN_C.sha256').read_text().split()[0]
    seen={k:set() for k in ('topology','traffic','timer')}
    earlier=[json.loads((ROOT/'A'/f'world_{i:02d}.json').read_text())['inputs'] for i in range(40)]
    earlier+=[json.loads((ROOT/'B'/f'{i:02}.json').read_text())[0]['inputs'] for i in range(20)]
    def register(d):
        for k in seen:
            assert len(d[k])==64 and d[k] not in seen[k]
            seen[k].add(d[k])
    for d in earlier: register(d)
    c={}
    for i in range(40):
        raw=json.loads((ROOT/'C'/f'world_{i:02d}.json').read_text())
        assert raw['index']==i and len(raw['rows'])==16
        register(raw['inputs'])
        for r in raw['rows']:
            k=(r['commit_delay'],r['summary'],r['R'],i)
            av.check(r,r['R'])
            assert r['offered']==1600 and k not in c
            c[k]=r
    assert set(c)==set(itertools.product(DELAYS,('wide','p3'),(1,3),range(40)))
    return c

def results(c):
    cells=[]; contrasts=[]
    def blocked(s,r,d):
        return np.array([c[d,s,r,i]['blocked'] for i in range(40)])
    inter={}
    for d in DELAYS:
        for r,s in itertools.product((1,3),('wide','p3')):
            cells.append(dict(commit_delay=f'{d:g}',R=r,summary=s,**av.summarize([c[d,s,r,i] for i in range(40)])))
        g={r:blocked('p3',r,d)-blocked('wide',r,d) for r in (1,3)}
        inter[d]=g[1]-g[3]
        for name,x in [('g1',g[1]),('g3',g[3]),('I',inter[d])]:
            contrasts.append(dict(contrast=name,commit_delay=f'{d:g}',role='descriptive',**av.contrast(x)))
    for name,x,role,test in [('I(2)-I(0)',inter[2.0]-inter[0.0],'primary',True),
                             ('I(0.5)-I(0)',inter[0.5]-inter[0.0],'second in fixed sequence',True),
                             ('I(10)-I(2)',inter[10.0]-inter[2.0],'descriptive',False)]:
        contrasts.append(dict(contrast=name,commit_delay='',role=role,**av.contrast(x,test)))
    return {'C_cells':av.csvtext(cells),'C_contrasts':av.csvtext(contrasts)}

def read(name,*cols):
    with (DATA/(name+'.csv')).open() as src:
        rows=list(csv.DictReader(src))
    out={tuple(r[k] for k in cols):r for r in rows}
    assert len(rows)==len(out)
    return out

def table():
    a=read('C_cells','commit_delay','R','summary')
    g=read('C_contrasts','contrast','commit_delay')
    rows=[r'\begin{tabular}{@{}rrrrrrrrrrl@{}}',r'\toprule',
          r' & & \multicolumn{2}{c}{Blocking, $R=1$} & \multicolumn{2}{c}{Blocking, $R=3$} & \multicolumn{2}{c}{$F_c$, $R=3$} & \multicolumn{3}{c}{P3 minus \wide{} (pp)} \\',
          r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}',
          r'$L_c$ & $L_c/\bar h$ & \wide{} & P3 & \wide{} & P3 & \wide{} & P3 & $g_1$ & $g_3$ & $g_1-g_3$ \\',r'\midrule']
    for d in DELAYS:
        k=f'{d:g}'
        vals=[float(a[k,r,s]['blocking_pct']) for r in ('1','3') for s in ('wide','p3')]
        vals+=[float(a[k,'3',s]['first_fail_pct']) for s in ('wide','p3')]
        q=g['I',k]
        rows.append(' & '.join([k,f'{d/HOLD:.3f}',*[f'{v:.2f}' for v in vals],
            *[f"${float(g[n,k]['mean_pp']):+.2f}$" for n in ('g1','g3')],
            f"${float(q['mean_pp']):+.2f}$ $[{float(q['low']):.2f},{float(q['high']):.2f}]$"])+r' \\')
    return '\n'.join(rows+[r'\bottomrule',r'\end{tabular}',''])

def claims():
    cells=read('C_cells','commit_delay','R','summary')
    g=read('C_contrasts','contrast','commit_delay')
    a=read('A_contrasts','M','contrast')
    text={k:' '.join((PAPER/name).read_text().split()) for k,name in TEXTS.items()}
    checks=[]
    def require(k,token):
        assert token in text[k],(k,token)
        checks.append(token)
    def f(x): return f'{float(x):.2f}'
    def pct(x): return '$'+f(x)+r'\%$'
    def rng(q): return '$'+f(q['mean_pp'])+'$~pp $['+f(q['low'])+','+f(q['high'])+']$'
    prim,sec,late=(g[k,''] for k in ('I(2)-I(0)','I(0.5)-I(0)','I(10)-I(2)'))
    assert prim['role']=='primary' and float(prim['p'])<.001 and float(prim['mean_pp'])>0
    assert float(sec['p'])<.001 and float(sec['mean_pp'])>0
    require('e',rng(g['I','2'])+' at $L_c=2$ and '+rng(g['I','0'])+' at $L_c=0$')
    require('e','$I(2)-I(0)$ was '+rng(prim)+' (Monte Carlo $p<0.001$)')
    require('e','positive in '+prim['positive']+' of 40 worlds')
    require('e','$I(0.5)-I(0)$ was '+rng(sec)+' (Monte Carlo $p<0.001$)')
    assert text['e'].count('Monte Carlo $p<0.001$')==2
    require('e','$'+f(a['8','g1-g3']['mean_pp'])+'$~pp of Experiment~A')
    p0,w0=cells['0','1','p3'],cells['0','1','wide']
    require('e','it blocked '+pct(p0['blocking_pct'])+' of offers against '+pct(w0['blocking_pct'])+r' for \wide{}')
    require('e','$g_1$ was '+rng(g['g1','0']))
    require('e','failed for '+pct(p0['first_fail_pct'])+' of the offers that reached setup, against '+pct(w0['first_fail_pct']))
    require('e','which is $'+f'{100*0.5/HOLD:.1f}'+r'\%$ of the mean holding time, $g_1$ was '+rng(g['g1','0.5']))
    require('e',rng(g['g1','2'])+' at $L_c=2$ and '+rng(g['g1','10'])+' at $L_c=10$')
    assert g['g1','10']['positive']=='40'
    require('e','$g_3$ was '+rng(g['g3','0'])+' at $L_c=0$, '+rng(g['g3','0.5'])+' at 0.5, '
            +rng(g['g3','2'])+' at 2 and '+rng(g['g3','10'])+' at 10')
    require('e','Experiment~A gave '+rng(a['8','g3'])+' at $L_c=2$')
    require('e','rose by a further '+rng(late)+' from $L_c=2$ to 10')
    p10,w10=cells['10','3','p3'],cells['10','3','wide']
    require('e','failed for '+pct(p10['first_fail_pct'])+' of the offers that reached setup, against '+pct(w10['first_fail_pct']))
    require('e','made $'+f(p10['attempts_per_offer'])+'$ reservation attempts per offer against $'+f(w10['attempts_per_offer'])+'$')
    parity=json.loads((ROOT/'C'/'parity.json').read_text())
    other=sum(r['commit_delay']!=2.0 for r in parity['rows'])
    assert len(parity['rows'])==280 and parity['experiment_a_trajectories_reproduced']==160
    require('m',f'{other} further trajectories of previously studied worlds at commit delays 0, 0.5 and 10')
    require('m','(640 trajectories). A record submitted')
    def one(k): return '$'+f(g['I',k]['mean_pp'])+'$~pp'
    require('d','the retry effect was '+one('0')+' when records were visible at once, '+one('2')
            +' at the default commit delay and '+one('10')+' at $L_c=10$')
    assert float(g['g1','0']['high'])<0
    require('d','still blocked $'+f(g['g3','10']['mean_pp'])+r'$~pp more than \wide{}')
    assert float(g['g3','10']['low'])>0
    require('d','The default delay is $'+f'{100*2/HOLD:.1f}'+r'\%$ of the mean holding time')
    require('letter','$'+f(g['I','0']['mean_pp'])+'$ points when updates were visible at once and $'
            +f(g['I','10']['mean_pp'])+'$ points at the longest commit delay tested')
    late=('0.5','2','10')
    assert float(g['g1','0']['high'])<0 and all(float(g['g1',k]['low'])>0 for k in late)
    assert all(float(g['g3',k]['mean_pp'])<.2*float(g['g1',k]['mean_pp']) for k in late)
    require('abstract','Yet extra pathlets can do harm. With loose limits, late updates and no retries, more requests fail. '
            'Retries recover most of this loss, and immediate updates prevent it')
    require('h','Blockchain delay can turn extra pathlets from a gain into a loss without retries. - Retries recover most of that loss')
    require('d','With a commit delay they did, and two more attempts removed most of it')
    write=9.472
    require('l',f'it took ${write:.1f}$\\,s on average to write a QoS record')
    require('l','For connections of five minutes, this gives a ratio of $'+f'{100*write/300:.1f}'+r'\%$, close to our default')
    assert [round(write*HOLD/float(k)/60) for k in ('0.5','10')]==[19,1]
    require('d',f'With the ${write:.1f}$\\,s measured for TRAQR')
    require('d','from about 19 minutes down to about one minute')
    require('i','when updates were visible at once ('+one('0')+')')
    require('i','as the commit delay grew, by '+one('10')+' at the longest delay in that experiment')
    require('r','It was '+one('0')+' when updates were visible at once and '+one('10')+' at $L_c=10$')
    assert all(float(g['I',x]['mean_pp'])<float(g['I',y]['mean_pp']) for x,y in (('0','0.5'),('0.5','2'),('2','10')))
    require('c','it was '+one('0')+' when records were visible at once and '+one('10')+' at the longest commit delay tested')
    print('Verified',len(checks),'Experiment C statements in the article.')

TEXTS={'e':'sections/06e-validation-c.tex','m':'sections/05-evaluation-setup.tex',
       'd':'sections/07-discussion.tex','c':'sections/08-conclusion.tex',
       'i':'sections/01-introduction.tex','r':'sections/06-results.tex','l':'sections/06b-ledger.tex',
       'abstract':'Elsevier-CompElecEng_InterDomain-QoS-Routing-Decomposition.tex',
       'letter':'cover_letter_Computers_Electrical_Engineering.tex','h':'highlights.txt'}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--paper',action='store_true')
    args=ap.parse_args()
    for k,v in results(load()).items():
        p=DATA/(k+'.csv')
        if args.write: p.write_text(v)
        assert p.read_text()==v, p
    f=DATA/'table_c.tex'
    expected=table()
    if args.write: f.write_text(expected)
    assert f.read_text()==expected
    print('Verified C (640 trajectories on 40 worlds), 15 paired contrasts, 2 CSV files and the table.')
    if args.paper:
        assert (PAPER/'sections'/'validation_c_table.tex').read_text()==expected
        claims()

if __name__=='__main__': main()
