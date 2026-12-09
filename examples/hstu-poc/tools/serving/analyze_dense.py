"""Analyze the pre-saturation extension using independent five-seed load groups."""
import argparse
import collections
import csv
import io
import json
import math
import statistics
import tarfile
from pathlib import Path

import numpy as np

ORIGINAL=(.25,.5,.75,1,1.5,2,3,4,5,7.5,10,15,20,30,50,75,100,150,200,300,500,750,1000,1500,2000)
MANTISSAS=(1,1.1,1.25,1.4,1.5,1.75,2,2.25,2.5,2.75,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,9)
TARGETS=sorted(set(ORIGINAL)|{round(a*10**e,4) for e in range(-1,4) for a in MANTISSAS if .25<=a*10**e<=2000})
SEEDS={33013,33179,33457,33809,34039}
RUN_FIELDS='model tokens phase frac offered achieved x bmax seed stable errors p99 p99_first p99_last p50 max_ms n sent completed peak_active mean_batch duration warmup drift_limit_ms'.split()
INT_FIELDS='tokens x bmax seed errors n sent completed peak_active'.split()
FLOAT_FIELDS='frac offered achieved p99 p99_first p99_last p50 max_ms mean_batch duration warmup drift_limit_ms'.split()

def normalize(r):
    row={k:r[k] for k in RUN_FIELDS}
    for k in INT_FIELDS:row[k]=int(row[k])
    for k in FLOAT_FIELDS:row[k]=float(row[k])
    row['stable']=str(row['stable'])=='True'
    return row

def write(path, rows):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load_archive(path,plan):
    raw,checks={},{}
    screens=[]
    complete={}
    with tarfile.open(path,'r|gz') as ar:
        for ent in ar:
            if not ent.isfile():continue
            p=Path(ent.name)
            if p.parts[:1]!=('data_dense',):continue
            if p.name=='complete.json':
                complete[p.parent.name]=json.load(ar.extractfile(ent))
                continue
            if len(p.parts)!=4:continue
            _,case,phase,_=p.parts
            if phase=='screen':
                if p.suffix=='.json':screens.append(json.load(ar.extractfile(ent)))
                continue
            if phase not in ('anchor','dense'):continue
            key=str(p.with_suffix(''))
            if p.suffix=='.json':
                assert key not in raw
                r=json.load(ar.extractfile(ent))
                m,l=case.split('-')
                raw[key]=normalize(dict(r,model=m,tokens=l))
            elif p.suffix=='.npz':
                assert key not in checks
                with np.load(io.BytesIO(ar.extractfile(ent).read())) as sample:
                    a=sample['arrival_s'].astype('f8')
                    lat=sample['latency_ms'].astype('f8')
                assert len(a)==len(lat) and np.all(np.diff(a)>=0) and np.all(lat>=0)
                h=len(a)//2
                checks[key]=(len(a),float(np.percentile(lat,99)),float(np.percentile(lat[:h],99)),
                             float(np.percentile(lat[h:],99)),float(np.max(a+lat/1000)))
    assert raw.keys()==checks.keys() and set(complete)==set(plan)
    by=collections.defaultdict(list)
    for key,r in raw.items():
        n,p99,early,late,end=checks[key]
        for actual,saved in [(p99,r['p99']),(early,r['p99_first']),(late,r['p99_last']),
                             (n/max(r['duration'],end-r['warmup']),r['achieved'])]:
            assert math.isclose(actual,saved,rel_tol=2e-6,abs_tol=2e-6),key
        assert n==r['n'] and r['completed']==r['sent'] and r['peak_active']<=r['x'],key
        stable=(r['achieved']>=.97*r['offered'] and r['p99_last']-r['p99_first']<=r['drift_limit_ms'] and r['completed']==r['sent'])
        assert stable==r['stable'],key
        by[(r['model']+'-'+str(r['tokens']),r['phase'],r['frac'])].append(r)
    for name,case in plan.items():
        assert len(case['points'])==complete[name]['points']
        for g in case['points']:
            rs=by.pop((name,g['kind'],g['frac']))
            assert len(rs)==5 and {r['seed'] for r in rs}==SEEDS
            assert len({(r['x'],r['bmax']) for r in rs})==1
            assert [rs[0]['x'],rs[0]['bmax']] in g['policies']
            assert min(r['n'] for r in rs)>=g['min_requests']
    assert not by
    return sorted(raw.values(),key=lambda r:(r['model'],r['tokens'],r['frac'],r['seed'])), screens,complete

def group(rs):
    d=collections.defaultdict(list)
    for r in rs:
        if r['x']>1 and r['bmax']==1:continue
        d[(r['model'],r['tokens']) , (r['frac'],r['x'],r['bmax'])].append(r)
    result=collections.defaultdict(dict)
    for (case,k),grp in d.items():
        assert len(grp) in (5,10) and len({r['seed'] for r in grp})==len(grp)
        result[case][k]=grp
    return result

def support(groups,target,stricter=False):
    best=None
    for (f,x,b),rs in groups.items():
        need=math.ceil(.8*len(rs)) if stricter else len(rs)//2+1
        valid=[r for r in rs if r['stable'] and r['errors']==0 and r['p99']<=target]
        if len(valid)<need:continue
        cap=sorted((r['achieved'] for r in valid),reverse=True)[need-1]
        key=(cap,len(valid)/len(rs),-f,-x,-b)
        if best is None or key>best[0]:
            origin='pooled anchor' if len(rs)==10 else ('dense' if rs[0]['phase']=='dense' else 'prior')
            best=(key,dict(stable_req_s=cap,offered_req_s=rs[0]['offered'],max_inflight=x,batch_cap=b,
                           passing_runs=len(valid),total_runs=len(rs),joint_support=need,source=origin))
    return best[1] if best else {}

def latency_for(groups,rate):
    edges=[]
    for rs in groups.values():
        q=sorted(r['p99'] for r in rs if r['stable'] and not r['errors'] and r['achieved']>=rate)
        need=len(rs)//2+1
        if len(q)>=need:edges.append(q[need-1])
    return min(edges) if edges else None

def spacing(fractions,plateau,base):
    levels=sorted({f*base/plateau for f in fractions if f*base<plateau}|{1.0})
    return max(y-x for x,y in zip(levels,levels[1:]))

def analyze(prior_dir,archive,plan_path,out):
    out.mkdir(exist_ok=True,parents=True)
    plan=json.loads(plan_path.read_text())
    new,screens,complete=load_archive(archive,plan)
    with (prior_dir/'confirmation_runs.csv').open() as fp:
        old=[normalize(r) for r in csv.DictReader(fp) if r['mode']=='t4s']
    baseline,combined=group(old),group(old+new)
    tables,summary,anchors=[],[],[]
    for (m,l),groups in sorted(combined.items(),key=lambda p:('SML'.index(p[0][0]),p[0][1])):
        case=plan[f'{m}-{l}']
        base=case['base']
        plateau=support(groups,2000)['stable_req_s']
        knee=latency_for(groups,.95*plateau)
        old_cap=case['previous_plateau']
        rates=sorted(set(k[0] for k in groups))
        newgroups=[r for r in new if r['model']==m and r['tokens']==l]
        sc=dict(model=m,tokens=l,new_loads=sum(p['kind']=='dense' for p in case['points']),total_loads=len(rates),
                peak_2s_req_s=plateau,p99_at_50pct_ms=latency_for(groups,.50*plateau),
                p99_at_80pct_ms=latency_for(groups,.80*plateau),p99_at_95pct_ms=knee,
                min_qualified_p99_ms=latency_for(groups,0),
                max_old_load_gap_pct=100*spacing(case['old_fractions'],old_cap,base),
                max_new_load_gap_pct=100*spacing(rates,old_cap,base))
        for t in TARGETS:
            win=support(groups,t)
            original=support(baseline[m,l],t)
            strong=support(groups,t,True)
            cap=win.get('stable_req_s','')
            actual=dict(model=m,tokens=l,mode='t4s',p99_target_ms=t,status='supported' if win else 'no qualifying measured rate',
                        stable_req_s=cap,offered_req_s=win.get('offered_req_s',''),max_inflight=win.get('max_inflight',''),
                        batch_cap=win.get('batch_cap',''),passing_runs=win.get('passing_runs',''),total_runs=win.get('total_runs',''),
                        joint_support=win.get('joint_support',''),source=win.get('source',''),
                        prior_req_s=original.get('stable_req_s',''),req_s_80pct_repeat_support=strong.get('stable_req_s',''),
                        rising=t<=knee,plot_point=t<=knee or t in ORIGINAL)
            tables.append(actual)
            if t in (10,100,1000):sc[f'req_s_at_{int(t)}ms']=cap
        summary.append(sc)
        for g in case['points']:
            if g['kind']!='anchor':continue
            f=g['frac'];x,b=g['policies'][0]
            a=baseline[m,l][f,x,b]
            z=[r for r in newgroups if r['phase']=='anchor' and r['frac']==f]
            med=lambda rs,k:statistics.median(r[k] for r in rs)
            a99,z99=med(a,'p99'),med(z,'p99')
            anchors.append(dict(model=m,tokens=l,offered_fraction=f,offered_req_s=f*base,x=x,batch_cap=b,
                                prior_median_p99_ms=a99,new_median_p99_ms=z99,p99_change_pct=100*(z99/a99-1),
                                prior_median_req_s=med(a,'achieved'),new_median_req_s=med(z,'achieved'),
                                prior_median_requests=med(a,'n'),new_median_requests=med(z,'n'),
                                prior_stable_clean=sum(r['stable'] and not r['errors'] for r in a),
                                new_stable_clean=sum(r['stable'] and not r['errors'] for r in z)))
    write(out/'capacity_by_target.csv',tables)
    write(out/'case_summary.csv',summary)
    write(out/'repeat_checks.csv',anchors)
    write(out/'new_runs.csv',new)
    audit=dict(cases=len(summary),new_loads=sum(s['new_loads'] for s in summary),new_runs=len(new),
               anchor_groups=len(anchors),screening_runs=len(screens),screen_errors=sum(bool(r['errors']) for r in screens),
               measured_requests=sum(r['n'] for r in new),sent=sum(r['sent'] for r in new),
               completed=sum(r['completed'] for r in new),error_runs=sum(bool(r['errors']) for r in new),
               unstable_runs=sum(not r['stable'] for r in new),targets=len(TARGETS),
               plotted=sum(bool(r['stable_req_s']) and r['plot_point'] for r in tables),
               job_ids=sorted({v['job'] for v in complete.values()}))
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('prior','archive','plan','out'):ap.add_argument(k,type=Path)
    args=ap.parse_args()
    print(analyze(args.prior,args.archive,args.plan,args.out))
