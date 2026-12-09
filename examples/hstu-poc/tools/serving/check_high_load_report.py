"""Independently verify each exported capacity choice from the five individual repetitions."""
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys

out=Path(sys.argv[1])
with (out/'runs.csv').open() as fp:runs=list(csv.DictReader(fp))
groups=defaultdict(lambda:defaultdict(list))
for r in runs:
    groups[r['model'],r['tokens']][r['profile']].append(r)
with (out/'capacity.csv').open() as fp:rows=list(csv.DictReader(fp))
assert len(rows)==18*87 and len(runs)==18*36*5+7*3*5
choices=0
for row in rows:
    budget=float(row['budget_ms'])
    for arm in ('best','refill','paced','depth2','depth2_at99','depth2_at100','mostbusy','at99','at100'):
        contenders=[]
        threshold={'at99':99.,'at100':100.,'depth2_at99':99.,'depth2_at100':100.}.get(arm,0.)
        for name,group in groups[row['model'],row['tokens']].items():
            if any(int(r['errors']) for r in group):continue
            if arm=='refill' and group[0]['sender'] not in ('refill','anticipate'):continue
            if arm.startswith('depth2') and int(group[0]['batch_depth'])!=2:continue
            if arm=='paced' and group[0]['sender']!='paced':continue
            valid=[r for r in group if r['stable']=='True' and float(r['p99_gate_ms'])<=budget and float(r['gpu_busy_pct'])>=threshold]
            if len(valid)<3:continue
            if arm=='mostbusy':
                floor=sorted((float(r['gpu_busy_pct']) for r in valid),reverse=True)[2]
                valid=[r for r in valid if float(r['gpu_busy_pct'])>=floor]
            q=sorted((float(r['achieved']) for r in valid),reverse=True)[2]
            valid=[r for r in valid if float(r['achieved'])>=q]
            busy=100*sum(float(r['busy_seconds']) for r in valid)/sum(float(r['window_seconds']) for r in valid)
            sort_key=(min(float(r['gpu_busy_pct']) for r in valid),q) if arm=='mostbusy' else (q,busy)
            contenders.append((sort_key,name,q,busy,{r['seed'] for r in valid}))
        choices+=1
        rate=row[arm+'_rate']
        if not contenders:
            assert rate==''
            continue
        winner=max(x[0] for x in contenders)
        valid=next(t for t in contenders if t[1]==row[arm+'_profile'])
        assert valid[0]==winner and float(rate)==valid[2]
        assert math.isclose(valid[3],float(row[arm+'_busy'])) and set(row[arm+'_seeds'].split('|'))==valid[4]
html=(out/'high_load_curves.html').read_text()
start=re.search(r'Plotly\.newPlot\(\s*"[^"]+"\s*,\s*(?=\[\{)',html)
traces,_=json.JSONDecoder().raw_decode(html[start.end():])
assert len(traces)==180
for i,trace in enumerate(traces):
    case=i//10;which=('previous','refill','paced','best','mostbusy')[(i%10)//2]
    key=('rate','busy')[i%2]
    g=[r for r in rows if r['model']=='SML'[case//6] and int(r['tokens'])==(1024,2048,4096,8192,16384,32768)[case%6] and r[which+'_rate']]
    assert trace['x']==[float(r['budget_ms']) for r in g] and trace['y']==[float(r[which+'_'+key]) for r in g]
for name in re.findall(r'\]\(([^)]+)\)',(out/'study.md').read_text()):assert (out/name).is_file(),name
print('Verified',choices,'capacity and cutoff decisions, 180 plotted traces, and all report links.')
