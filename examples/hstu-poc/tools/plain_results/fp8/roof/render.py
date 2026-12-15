"""Plot 18 C1024 speed rooflines using the frozen dispatcher and timed physical requests."""
import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from model import DENSE_HISTORIES, model_row, parse_route
from shapes import MODELS, BATCHES, HISTORIES, TILE

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter

WORKFLOWS = ('fetch','recompute')
COLOR = {'fetch':'#00658a','recompute':'#aa421f'}
TITLE = {'fetch':'FP8 RDMA fetch','recompute':'BF16 full recompute'}


def csv_rows(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def field(row, *names, required=True):
    for name in names:
        if row.get(name) not in ('',None):
            return row[name]
    if required:
        raise ValueError(f'Missing {names[0]} in {row}')
    return ''


def shape(row):
    return field(row,'model'), int(field(row,'B','batch')), int(field(row,'H','history'))


def check_keys(keys, required, name):
    missing, extra = required - keys, keys - required
    if missing or extra:
        raise ValueError(f'{name}: {len(missing)} missing (first {sorted(missing)[:3]}), '
                         f'{len(extra)} unexpected (first {sorted(extra)[:3]})')


def read_policy(path):
    policy = {}
    for row in csv_rows(path):
        k = shape(row)
        if k in policy:
            raise ValueError(f'Duplicate frozen policy for {k}')
        route = field(row,'producer','fetch_route','route','variant')
        _, rp, rm = parse_route(route)
        for key,expected in [('producer_cap',rp),('consumer_cap',rm),('producer_reg',rp),('math_reg',rm)]:
            if row.get(key) and int(row[key]) != expected:
                raise ValueError(f'Policy at {k}: {key} disagrees with {route}')
        policy[k] = route,rp,rm
    expected = {(m,b,h) for m in MODELS for b in BATCHES for h in DENSE_HISTORIES}
    check_keys(set(policy),expected,'Dense dispatcher table')
    return policy


def observations(path, policy):
    groups = defaultdict(list)
    for row in csv_rows(path):
        k = shape(row)
        arm = field(row,'workflow')
        if arm not in WORKFLOWS or k not in policy:
            raise ValueError(f'Unknown workflow or shape {k}, {arm}')
        if row.get('C') and int(row['C']) != 1024:
            raise ValueError(f'Unmatched candidate count for {k}')
        if row.get('group') and int(row['group'])!=1:
            raise ValueError(f'Unmatched quantization scale group for {k}')
        route = field(row,'producer','route')
        mode = field(row,'mode',required=False)
        if mode and mode != (TILE if arm=='fetch' else 'recompute'):
            raise ValueError(f'Wrong transport/control {k} {mode}')
        expected,rp,rm = policy[k]
        if arm=='fetch' and route!=expected:
            raise ValueError(f'Captured route {route} differs from frozen route {expected} at {k}')
        p = field(row,'producer_reg','producer_cap',required=arm=='recompute')
        m = field(row,'math_reg','consumer_cap',required=arm=='recompute')
        if (p and int(p)!=rp) or (m and int(m)!=rm):
            raise ValueError(f'Mismatched physical register budgets {k} {arm}: {p}/{m}, expected {rp}/{rm}')
        ms, n = float(field(row,'host_mean_ms','measured_ms')),int(field(row,'n','samples'))
        if not (0<ms<math.inf and n>0):
            raise ValueError(f'Invalid host samples {k} {arm}')
        digest = field(row,'binary_sha256')
        if not re.fullmatch('[a-fA-F0-9]{64}',digest):
            raise ValueError(f'Invalid native digest at {k} {arm}')
        job = field(row,'job','measurement_job')
        pub = int(field(row,'publication_rows','pub_rows')) if arm=='fetch' else 0
        block = field(row,'block','paired_round',required=False)
        count = int(field(row,'blocks',required=False) or 1)
        if count < 1:
            raise ValueError(f'Empty block series {k} {arm}')
        groups[(*k,arm)].append(dict(route=route,ms=ms,n=n,job=job,sha=digest,pub=pub,
                                     block=block,count=count,source=field(row,'source',required=False)))
    keys = {(m,b,h,a) for m in MODELS for b in BATCHES for h in HISTORIES for a in WORKFLOWS}
    check_keys(set(groups),keys,'Physical measurements')
    output = {}
    for key, vals in groups.items():
        m,b,h,arm=key
        route,p,r=policy[m,b,h]
        if len({(v['pub'],v['route'],v['sha']) for v in vals})!=1:
            raise ValueError(f'Mixed binaries/routes or publication groups at {key}')
        if len(vals)>1 and (any(v['block']=='' or v['count']!=1 for v in vals) or
                len({(v['job'],v['block']) for v in vals})!=len(vals)):
            raise ValueError(f'Duplicate or ambiguous per-block rows at {key}')
        times=[v['ms'] for v in vals]
        output[key]=dict(measured_ms=fmean(times),samples=sum(v['n'] for v in vals),
                         blocks=sum(v['count'] for v in vals),measurement_jobs=' '.join(sorted({v['job'] for v in vals})),
                         measured_producer=vals[0]['route'],binary_sha256=vals[0]['sha'],
                         measurement_sources=' '.join(sorted({v['source'] for v in vals})),pub=vals[0]['pub'])
    return output


def project(policy, measured):
    for (m,b,h), (route,rp,rm) in sorted(policy.items(),key=lambda x:('SML'.index(x[0][0]),*x[0][1:])):
        for arm in WORKFLOWS:
            key = m,b,h,arm
            route_name = route if arm=='fetch' else f'BF16 {rp}/{rm}'
            row = dict(model_row(m,b,h,arm,route_name),producer_cap=rp,consumer_cap=rm)
            obs = measured.get(key)
            if obs and obs['pub']!=row['pub_rows']:
                raise ValueError(f'Measured and modeled publication widths differ at {key}')
            row.update(measured_ms='',measured_TFLOPs='',samples='',blocks='',measurement_jobs='',
                       measured_producer='',binary_sha256='',measurement_sources='')
            if obs:
                row.update((k,v) for k,v in obs.items() if k!='pub')
                row['measured_TFLOPs']=row['useful_tensor_FLOPs']/(obs['measured_ms']*1e9)
            yield row


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_page(model,batch,points,axis_limits):
    fig, ax = plt.subplots(figsize=(7.7,4.9),layout='constrained')
    ax.set(xscale='log',yscale='log',xlim=axis_limits[0],ylim=axis_limits[1],
           xlabel='Arithmetic intensity (useful tensor FLOPs per modeled HBM byte)',
           ylabel='Whole-request speed (TFLOP/s)')
    ax.set_title(f'Model {model}  ·  batch {batch}  ·  1,024 candidates',loc='left',fontweight='semibold',pad=12)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    for ticks,limits,setter in [([100,150,250,400,650,1000,1600,2500,4000,6400],axis_limits[0],ax.set_xticks),
                                ([25,40,60,100,160,250,400,650,1000],axis_limits[1],ax.set_yticks)]:
        setter([t for t in ticks if limits[0]<t<limits[1]])
    ax.spines[['top','right']].set_visible(False)
    ax.grid(True,which='major',color='#dce2e5',lw=.55)
    ax.set_axisbelow(True)
    handles=[]
    for arm in WORKFLOWS:
        rows=[r for r in points if r['workflow']==arm]
        observed=[r for r in rows if r['measured_ms']!='']
        x=[r['arithmetic_intensity'] for r in rows]
        ax.plot(x,[r['sol_TFLOPs'] for r in rows],color=COLOR[arm],lw=1.55,ls=(0,(4,2.4)))
        ax.plot([r['arithmetic_intensity'] for r in observed],[r['measured_TFLOPs'] for r in observed],
                color=COLOR[arm],lw=1.8,marker='o',ms=2.4)
        # The horizontal axis is intensity. Label the history endpoints so
        # direction remains legible even for a curve that bends backwards.
        for endpoint,label in [(observed[0],'512'),(observed[-1],'32k')]:
            x_end=endpoint['arithmetic_intensity']
            align='right' if x_end>axis_limits[0][1]/1.25 else 'left'
            side=-3 if align=='right' else 3
            ax.annotate(label,(x_end,endpoint['measured_TFLOPs']),xytext=(side,6),
                        textcoords='offset points',ha=align,va='bottom',color=COLOR[arm],
                        fontsize=7.5,annotation_clip=False)
        for style,mark,kind in [('-', 'o','measured'),((0,(4,2.4)),None,'modeled SoL')]:
            handles.append(Line2D([],[],color=COLOR[arm],lw=1.65,ls=style,marker=mark,ms=3,
                                  label=f'{TITLE[arm]} · {kind}'))
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0.,-0.22),ncol=2,
              frameon=False,fontsize=8.7,columnspacing=2.1,handlelength=2.65)
    ax.text(1.0,1.035,'History 512–32,768 per user',transform=ax.transAxes,ha='right',color='#4d5d64',fontsize=8.7)
    return fig


def render(rows,out):
    speeds=[r['sol_TFLOPs'] for r in rows]+[r['measured_TFLOPs'] for r in rows if r['measured_TFLOPs']!='']
    intensities=[r['arithmetic_intensity'] for r in rows]
    limits=((min(intensities)*.87,max(intensities)*1.12),(min(speeds)*.86,max(speeds)*1.16))
    with PdfPages(out/'speed-rooflines.pdf',metadata={'Title':'Paired FP8 fetch and BF16 recompute speed rooflines'}) as pdf:
        for m in MODELS:
            for b in BATCHES:
                selected=[r for r in rows if (r['model'],r['B'])==(m,b)]
                fig=plot_page(m,b,selected,limits)
                stem=f'{m.lower()}-b{b}-speed'
                fig.savefig(out/f'{stem}.png',dpi=175)
                fig.savefig(out/f'{stem}.pdf')
                pdf.savefig(fig)
                plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations',type=Path)
    parser.add_argument('policy_grid',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    policy=read_policy(args.policy_grid)
    measured=observations(args.observations,policy)
    rows=list(project(policy,measured))
    write_csv(args.out/'speed-rooflines.csv',rows)
    render(rows,args.out)
    # Identify the actual input used, even if a later calibration is generated elsewhere.
    receipt='\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}'
                       for p in (args.observations,args.policy_grid))
    (args.out/'roofline-inputs.sha256').write_text(receipt+'\n')
    print(f'{len(measured)} timed arms · {len(rows)} modeled arms · 18 speed diagrams')

if __name__=='__main__':
    main()
