import argparse, csv, itertools
from pathlib import Path
from analyze_validation import ROOT, TAGS, DIMS
DATA=ROOT/'analysis'
PAPER=ROOT.parents[2]/'Elsevier-CompElecEng'/'sections'

def load(name,*cols):
    with (DATA/(name+'.csv')).open() as src:
        rows=list(csv.DictReader(src))
    out={tuple(r[c] for c in cols):r for r in rows}
    assert len(rows)==len(out)
    return out

def validation_a():
    a=load('A_cells','summary','search','M','R')
    rows=[r'\begin{tabular}{@{}llrrrrrr@{}}',r'\toprule',
          r' & & \multicolumn{2}{c}{Blocking (\%)} & \multicolumn{2}{c}{No candidate (\%)} & \multicolumn{2}{c}{Exhausted (\%)} \\',
          r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
          r'Search & $R$ & \wide{} & P3 & \wide{} & P3 & \wide{} & P3 \\',r'\midrule']
    for j,r in itertools.product(('2D','3D'),('1','3')):
        vals=[float(a[t,j,'8',r][k]) for k in ('blocking_pct','no_candidate_pct','exhausted_pct') for t in ('wide','p3')]
        rows.append(' & '.join([j,r,*[f'{v:.2f}' for v in vals]])+r' \\')
    return '\n'.join(rows+[r'\bottomrule',r'\end{tabular}',''])

def validation_b():
    b=load('B_cells','demand','budget_kib','delay','summary')
    c=load('B_contrasts','demand','budget_kib','delay','comparator')
    rows=[r'\begin{tabular}{@{}llrrrrrrrr@{}}',r'\toprule',
          r' & & & \multicolumn{5}{c}{Blocking (\%)} & \multicolumn{2}{c}{Gap vs.\ P3 (pp)} \\',
          r'\cmidrule(lr){4-8}\cmidrule(lr){9-10}',
          r'Demand & KiB & ms & \wide{} & \elig{} & P2 & \fastwide{} & P3 & \wide{} & \elig{} \\']
    for d,t,h in itertools.product(*DIMS):
        if h==100: rows.append(r'\midrule')
        r=[d.capitalize() if h==100 else '',str(t) if h==100 else '',str(h)]
        vals=[round(float(b[d,str(t),str(h),s]['blocking_pct']),2) for s in TAGS]
        r.extend([f'{x:.2f}' if x!=min(vals) else r'\textbf{'+f'{x:.2f}'+'}' for x in vals])
        for t0 in ('wide','elig'):
            q=c[d,str(t),str(h),t0]
            v=float(q['mean_pp'])
            r.append(f'${v:+.2f}'+('^{*}' if float(q['p_holm'])<.05 else '')+'$')
        rows.append(' & '.join(r)+r' \\')
    return '\n'.join(rows+[r'\bottomrule',r'\end{tabular}',''])

def excess():
    b=load('B_cells','demand','budget_kib','delay','summary')
    settings=list(itertools.product(*DIMS))
    blocked={(k,s):int(b[k[0],str(k[1]),str(k[2]),s]['blocked']) for k in settings for s in TAGS}
    assert all(int(b[k[0],str(k[1]),str(k[2]),s]['offered'])==32000 for k in settings for s in TAGS)
    best={k:min(blocked[k,s] for s in TAGS) for k in settings}
    assert all(sum(blocked[k,s]==best[k] for s in TAGS)==1 for k in settings)
    gap={s:{k:(blocked[k,s]-best[k])/320 for k in settings} for s in TAGS}
    kib={(c,s):sum(float(b[d,str(c),str(h),s]['mean_KiB']) for d in DIMS[0] for h in DIMS[2])/8
         for c in DIMS[1] for s in TAGS}
    return settings,blocked,gap,kib

def validation_b_excess():
    settings,blocked,gap,kib=excess()
    def line(label,vals):
        return ' & '.join([label,*vals])+r' \\'
    rows=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
          r' & \wide{} & \elig{} & P2 & \fastwide{} & P3 \\',r'\midrule',
          line('Entries per border pair',['1','1',r'$\le 2$',r'$\le 2$',r'$\le 3$']),
          line('Largest excess over the best summary (pp)',[f'{max(gap[s].values()):.2f}' for s in TAGS]),
          line('Mean excess over the 16 settings (pp)',[f'{sum(gap[s].values())/16:.2f}' for s in TAGS]),
          line('Settings with the lowest blocking',[str(sum(v==0 for v in gap[s].values())) for s in TAGS])]
    for c in DIMS[1]:
        label=f'{c:,}'.replace(',','{,}')
        rows.append(line(rf'Mean KiB at the {label}\,KiB ceiling',
                         [f'{kib[c,s]:,.0f}'.replace(',','{,}') for s in TAGS]))
    return '\n'.join(rows+[r'\bottomrule',r'\end{tabular}',''])

def validate_claims():
    import json
    text={key:' '.join((PAPER/(fn+'.tex')).read_text().split()) for key,fn in
          [('a','06c-validation-a'),('b','06d-validation-b'),('d','07-discussion'),
           ('c','08-conclusion'),('m','05-evaluation-setup'),('i','01-introduction'),('r','06-results')]}
    for k,f in [('abstract','Elsevier-CompElecEng_InterDomain-QoS-Routing-Decomposition.tex'),
                ('letter','cover_letter_Computers_Electrical_Engineering.tex'),('h','highlights.txt')]:
        text[k]=' '.join((PAPER.parent/f).read_text().split())
    checks=[]
    def require(k,token):
        assert token in text[k], (k,token)
        checks.append(token)
    def n(x): return f'{int(x):,}'.replace(',','{,}')
    def f(x): return f'{float(x):.2f}'
    def pct(x): return '$'+f(x)+r'\%$'
    def rng(q):
        return '$'+f(q['mean_pp'])+'$~pp $['+f(q['low'])+','+f(q['high'])+']$'
    def kib(x): return '$'+f"{float(x['mean_KiB']):,.1f}".replace(',','{,}')+'$'
    a=load('A_cells','summary','search','M','R')
    g=load('A_contrasts','M','contrast')
    primary=g['8','g1-g3']
    mech=g['8','s3-s1']
    w,p,v=(a[x,j,'8','3'] for x,j in [('wide','3D'),('p3','3D'),('p3','2D')])
    share=f"{100*float(w['mean_KiB'])/float(p['mean_KiB']):.1f}"
    for k in ('letter','c','d','i'):
        require(k,'$'+share+r'\%$')
    require('i','They reduced blocking by $'+f(primary['mean_pp'])+'$~pp more for up to three pathlets')
    require('letter','reduced blocking by $'+f(primary['mean_pp'])+'$ percentage points more for up to three pathlets than for the widest crossing alone')
    require('c','reduced blocking by $'+f(primary['mean_pp'])+r'$~pp more for \pathlet{3} than for \wide{}')
    require('letter', '$['+f(primary['low'])+','+f(primary['high'])+']$')
    assert float(g['8','g1']['low'])>0 and float(g['8','g3']['low'])<0<float(g['8','g3']['high'])
    assert float(share)<20
    require('abstract','Under loose delay limits, the widest pathlet alone usually serves about as many requests as up to three, with far less traffic')
    require('h','At loose delay limits, the widest pathlet alone does about as well as up to three')
    require('d','It blocked fewer offers than extra pathlets with one attempt and about as many with three, and it published far fewer bytes')
    assert float(g['8','s1']['low'])<0<float(g['8','s1']['high']) and float(g['8','s3']['low'])>0
    require('abstract','Bandwidth-aware search also helps mainly on retries')
    require('r',f"the advantage of this search grew from ${float(g['8','s1']['mean_pp']):.3f}$~pp with one attempt to ${f(g['8','s3']['mean_pp'])}$~pp with three")
    require('r','With one attempt they blocked $'+f(g['8','g1']['mean_pp'])+'$~pp more offers than the widest crossing alone')
    for k in ('g1','g3','g1-g3','s3-s1'): require('a',rng(g['8',k]))
    for q in (primary,mech):
        assert float(q['p'])<.001 and float(q['mean_pp'])>0
    assert text['a'].count('Monte Carlo $p<0.001$')==2
    require('a',primary['positive']+' of 40')
    require('d',g['8','g1']['positive']+' of the 40')
    require('a',f(g['64','g1-g3']['mean_pp']))
    require('a',f"{float(g['8','s1']['mean_pp']):.3f}")
    require('a',f(g['8','s3']['mean_pp']))
    require('a',n(int(w['no_candidate'])-int(p['no_candidate']))+' fewer')
    require('a',n(int(p['setup_exhausted'])-int(w['setup_exhausted']))+' more')
    require('a',n(int(w['blocked'])-int(p['blocked']))+' fewer')
    require('a',n(int(p['no_candidate'])-int(v['no_candidate']))+' more')
    require('a',n(int(v['setup_exhausted'])-int(p['setup_exhausted']))+' fewer')
    for row in (p,w):
        require('a',kib(row))
        require('a',n(row['attempts_total']))
    changes=load('A_M64_minus_M8','summary','search','R')
    assert changes['p3','3D','3']['zero']=='33' and changes['wide','3D','3']['zero']=='40'
    b=load('B_cells','demand','budget_kib','delay','summary')
    c=load('B_contrasts','demand','budget_kib','delay','comparator')
    cls=load('B_classes','demand','budget_kib','delay','summary','bw')
    for h,t in [('100','wide'),('150','wide'),('100','elig')]:
        vals=[float(q['mean_pp']) for (d,z,j,s),q in c.items() if s==t and j==h]
        require('b','$'+f(min(vals))+'$ to $'+f(max(vals))+'$')
    assert sum(float(q['p_holm'])<.05 and float(q['mean_pp'])>0 for (*_,s),q in c.items() if s=='elig')==15
    near=[float(q['mean_pp']) for (d,z,j,s),q in c.items() if s=='wide' and j in ('100','150')]
    far=[float(q['mean_pp']) for (d,z,j,s),q in c.items() if s=='wide' and j=='300']
    assert min(near)>0 and sum(x<0 for x in far)==3
    require('r','blocked $'+f(min(near))+'$ to $'+f(max(near))+r'$~pp fewer offers than the widest crossing at 100 and 150\,ms')
    require('r','the two differed by at most $'+f(max(map(abs,far)))+'$~pp, and three of the four differences favored the widest crossing')
    fast=[float(c['mixed',z,'300','elig']['mean_pp']) for z in ('600','1800')]
    require('r','it blocked $'+f(min(fast))+'$ to $'+f(max(fast))+'$~pp more offers than up to three pathlets')
    sig=[k for k,q in c.items() if float(q['p_holm'])<.05 and k[-1]=='wide']
    assert len(sig)==10 and sum(k[2] in ('100','150') for k in sig)==8
    assert ('mixed','600','300','wide') in sig and ('mixed','1800','200','wide') in sig
    assert sum(float(c[d,str(t),'200','wide']['mean_pp'])*float(c[d,str(t),'300','wide']['mean_pp'])<0
               for d,t in itertools.product(*DIMS[:2]))==3
    v=c['mixed','600','300','wide']
    require('b',rng(dict(mean_pp=-float(v['mean_pp']),low=-float(v['high']),high=-float(v['low']))))
    require('b',f"adjusted $p={float(v['p_holm']):.3f}$")
    for h in ('100','300'):
        w,p=[b['mixed','600',h,t] for t in ('wide','p3')]
        for col in ['no_candidate','setup_exhausted','blocked']:
            require('b',n(abs(int(w[col])-int(p[col]))))
    for row in (p,w):
        require('b',pct(row['denied_pct']))
        require('b',kib(row))
    for t in ('p3','elig'):
        for bw in ('10','40'):require('b',pct(cls['mixed','1800','300',t,bw]['blocking_pct']))
    for t in ('p3','fastwide'):
        for k in ('blocking_pct','denied_pct'): require('b',pct(b['mixed','600','150',t][k]))
        j=b['mixed','1800','200',t]
        require('d',pct(j['blocking_pct']))
        require('d',kib(j))
    diffs=[]
    for d,t in itertools.product(*DIMS[:2]):
        assert min(TAGS,key=lambda x:float(b[d,str(t),'200',x]['blocking_pct']))=='fastwide'
        diffs.append((int(b[d,str(t),'100','p3']['blocked'])-int(b[d,str(t),'100','p2']['blocked']))/320)
    require('b',f'${min(diffs):+.2f}$ to ${max(diffs):+.2f}$')
    settings,blocked,gap,kib=excess()
    worst={s:max(gap[s].values()) for s in TAGS}
    single=[(blocked[k,'wide']-blocked[k,'elig'])/320 for k in settings]
    assert all((x>0)==(k[2] in (100,150)) for k,x in zip(settings,single))
    require('abstract','Under tight limits, a fast pathlet is the better single choice')
    require('b','ranged from $'+f(min(map(abs,single)))+'$ to $'+f(max(map(abs,single)))+'$~pp. A domain')
    require('b',r'\wide{} blocked up to $'+f(worst['wide'])+r'$~pp more and \elig{} up to $'+f(worst['elig'])+'$~pp more')
    one={k:min(gap['wide'][k],gap['elig'][k]) for k in settings}
    assert all(max(DIMS[2],key=lambda h:one[d,t,h])==150 for d,t in itertools.product(*DIMS[:2]))
    mid,loose=([v for k,v in one.items() if k[2]==h] for h in (150,300))
    span='$'+f(min(mid))+'$ to $'+f(max(mid))+'$~pp'
    better='the better single crossing blocked '+span+' more offers than the best summary'
    require('b','by up to $'+f(max(one.values()))+r'$~pp. This gap was largest at 150\,ms in all four combinations of demand and ceiling, with '
            +span+', and at most $'+f(max(loose))+r'$~pp at 300\,ms. With at most two entries')
    require('i',r'Extra pathlets helped most at the bound of 150\,ms, between these extremes. There, even '+better
            +r'. At 300\,ms this gap was at most $'+f(max(loose))+'$~pp')
    require('r',r'Extra pathlets helped most at 150\,ms, between the tightest and the loosest bounds. There, even '+better)
    require('d','The better of the two blocked '+span+' more offers than the best summary')
    require('c',r'Extra pathlets helped most at 150\,ms. There, even '+better)
    require('letter',r'Extra pathlets helped most at a delay bound of 150\,ms, between the tightest and the loosest bounds')
    require('abstract','Extra pathlets help most between these extremes')
    require('b','within $'+f(worst['fastwide'])+'$~pp of the best summary in every setting')
    require('b','stayed within $'+f(worst['p3'])+'$~pp. The mean blocking')
    pair=[(blocked[k,'fastwide']-blocked[k,'p3'])/320 for k in settings]
    require('b',f'ranged from ${min(pair):+.2f}$ to ${max(pair):+.2f}$~pp')
    require('b',f'lower in {sum(x<0 for x in pair)} of the 16 settings')
    fewer=f"{100*(1-kib[1800,'fastwide']/kib[1800,'p3']):.1f}"
    require('b','published $'+fewer+r'\%$ fewer bytes than \pathlet{3}')
    require('d','up to $'+f(worst['wide'])+r'$~pp for \wide{} and up to $'+f(worst['elig'])+r'$~pp for \elig{}')
    require('d','within $'+f(worst['fastwide'])+'$~pp of the best summary in all 16 settings')
    require('d','stayed within $'+f(worst['p3'])+'$~pp and published more bytes')
    assert all(kib[c,'p3']>kib[c,'fastwide'] for c in DIMS[1])
    require('d',f'by ${min(pair):+.2f}$ to ${max(pair):+.2f}$~pp across the 16 settings')
    require('c','blocked up to $'+f(worst['wide'])+'$~pp more offers than the best summary')
    require('c','the fastest crossing with free bandwidth up to $'+f(worst['elig'])+'$~pp more')
    require('c','\\fastwide{}, with at most two entries, stayed within $'+f(worst['fastwide'])+'$~pp of the best in every setting, and \\pathlet{3} within $'+f(worst['p3'])+'$~pp')
    require('letter','blocked up to $'+f(worst['wide'])+'$ percentage points more requests than the best summary')
    require('letter','up to $'+f(worst['elig'])+'$')
    assert worst['fastwide']<1
    require('abstract','One fast and one wide pathlet, the pair we propose, stay close to the best at every tested limit')
    require('h','One fast and one wide pathlet stay close to the best at every tested delay limit')
    require('letter','One fast and one wide crossing together stayed within $'+f(worst['fastwide'])+'$ points')
    require('i',f'Across the {len(settings)} settings, the widest crossing blocked up to $'+f(worst['wide'])
            +'$~pp more offers than the best summary, and the fastest one with free bandwidth up to $'+f(worst['elig'])
            +'$~pp. A fast and a wide pathlet together stayed within $'+f(worst['fastwide'])+'$~pp')
    require('r','A fast and a wide pathlet together stayed within $'+f(worst['fastwide'])+f'$~pp of the best summary in all {len(settings)} settings of Experiment~B')
    assert worst['fastwide']<min(worst['wide'],worst['elig'])
    require('d','If the bounds are mixed or unknown, one fast and one wide pathlet together avoided the largest losses we observed')
    assert len(json.loads((ROOT/'A/parity.json').read_text())['rows'])==140
    print('Verified',len(checks),'validation claims and checked the direction of every adjusted comparison.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--paper',action='store_true')
    args=ap.parse_args()
    for study,func in [('a',validation_a),('b',validation_b),('b_excess',validation_b_excess)]:
        f=DATA/f'table_{study}.tex'
        expected=func()
        if args.write: f.write_text(expected)
        assert f.read_text()==expected
        if args.paper:
            path=PAPER/f'validation_{study}_table.tex'
            assert path.read_text()==expected
    print('The three tables for Experiments A and B match the paired analyses.')
    if args.paper: validate_claims()
