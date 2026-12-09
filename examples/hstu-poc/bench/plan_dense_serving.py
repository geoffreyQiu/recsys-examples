"""Plan additional offered loads using the preceding per-tile confirmation runs."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from serving_campaign import CELLS

def candidates(groups, frac):
    ranking = []
    for (x,b),rs in groups[frac].items():
        assert len(rs)==5 and len({r['seed'] for r in rs})==5
        ok=[r for r in rs if r['stable']=='True' and int(r['errors'])==0]
        if not ok: continue
        ranking.append((len(ok)<3, median(float(r['p99']) for r in ok),x,b))
    return [(x,b) for _,_,x,b in sorted(ranking)]

def build(previous, cells_by_lane=CELLS):
    with previous.open() as source:
        rows=[r for r in csv.DictReader(source) if r['mode']=='t4s' and (r['x']=='1' or int(r['bmax'])>1)]
    plan={}
    for lane,cells in enumerate(cells_by_lane):
        for m,length in cells:
            rs=[r for r in rows if r['model']==m and int(r['tokens'])==length]
            groups=defaultdict(lambda:defaultdict(list))
            for r in rs:
                groups[float(r['frac'])][int(r['x']),int(r['bmax'])].append(r)
            rates=sorted(groups)
            base=float(rs[0]['offered'])/float(rs[0]['frac'])
            plateau=max(sorted([float(r['achieved']) for r in grp if r['stable']=='True' and int(r['errors'])==0],reverse=True)[2]
                        for by in groups.values() for grp in by.values()
                        if sum(r['stable']=='True' and int(r['errors'])==0 for r in grp)>=3)
            new=[]
            for lo,hi in zip(rates,rates[1:]):
                if lo*base >= plateau: break
                near=candidates(groups,lo)[:1]+candidates(groups,hi)[:1]
                if not near:
                    near=candidates(groups,min((r for r in rates if candidates(groups,r)),key=lambda r:abs(r-lo)))[:1]
                opt=list(dict.fromkeys(near))
                width=(hi-lo)*base/plateau
                # Fill the rising region to within 5% of previous measured capacity,
                # including the sparse onset and the shoulder below the plateau.
                count=max(1,math.ceil(width/.05-1e-8))
                if hi<=.100001 and width>.017: count=max(2,count)
                if lo>=.8 and width>.022:count=max(2,count)
                for j in range(1,count):
                    frac=round(lo+(hi-lo)*j/count,5)
                    if frac*base>=plateau:continue
                    new.append(dict(kind='dense',frac=frac,lo=lo,hi=hi,policies=opt))
            # Recheck fixed policies with independent seeds so both cohorts
            # can be compared and pooled at exactly the same load and policy.
            anchors=[dict(kind='anchor',frac=f,policies=candidates(groups,f)[:1]) for f in (.25,.8)]
            def budgets(item):
                f=item['frac']
                item['min_requests']=400 if f<.1 else 800
                item['min_seconds']=8
                assert item['policies']
            for item in new+anchors:budgets(item)
            plan[f'{m}-{length}']=dict(lane=lane,base=base,previous_plateau=plateau,
                                       old_fractions=rates,points=new+anchors)
    return plan

if __name__=='__main__':
    p=build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(p,indent=2)+'\n')
    times=defaultdict(float)
    for name,case in p.items():
        sec=0
        for g in case['points']:
            q=g['frac']*case['base']
            sec+=5*(max(g['min_seconds'],g['min_requests']/q)+max(.6,min(2,12/q)))
            if len(g['policies'])>1:sec+=len(g['policies'])*(max(2,36/q)+max(.6,min(2,12/q)))
        times[case['lane']]+=sec
        print(name,len(case['points'])-2,round(sec/60))
    print('Lane estimates in minutes', {k:round(v/60) for k,v in times.items()})
