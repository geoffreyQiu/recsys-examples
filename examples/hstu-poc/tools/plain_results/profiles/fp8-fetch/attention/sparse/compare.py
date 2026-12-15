"""Compare exactly the same query owner, phase source regions and tile regions in both observers."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze import csvs,groups
PHASES={0:'no phase',1:'K/V stage waits',2:'scale/mask/SiLU/cast',3:'QK/PV issue+retirement',4:'empty timer pair per tile'}
def read(path):
    with (gzip.open(path,'rt',newline='') if path.suffix=='.gz' else path.open(newline='')) as stream:
        return list(csv.DictReader(stream))

def main(raw,out):
    detailed=read(out/'per-lane-operation-sums.csv.gz')
    native={(r['model'],r['H'],r['layer']):float(r['median_us']) for r in read(out.parent/'request/layers.csv') if r['arm']=='physical' and r['phase']=='attention'}
    cal={(r['model'],r['H']):r for r in read(out/'probe-calibration.csv')}
    summary=[];stages=[];allrows=[];allruns=[];compact=[]
    for m in 'SM':
        readrows=lambda p: {str(r['H']):r for r in map(json.loads,p.read_text().splitlines())}
        control,observed=[readrows(raw/f'{m}-{a}.jsonl') for a in ('0','1')]
        for h in ('512','1024','2048'):
            s=read(raw/f'{m}-h{h}-sparse.csv')
            allrows.extend(s)
            runs=json.loads((raw/f'{m}-h{h}-samples.json').read_text());bycode=groups(s,['mode'])
            if control[h]['reference_digests']!=observed[h]['reference_digests'] or len(control[h]['reference_digests'])!=8:raise ValueError('Bank references mismatch')
            if any(control[h]['reference_digests'][r['rep']%8]!=r['score_sha256'] for r in runs):raise ValueError('Sample oracle mismatch')
            if any(sorted(r['rep']%8 for r in runs if r['mode']==k)!=list(range(8)) for k in PHASES):raise ValueError('Mode/Bank imbalance')
            allruns.extend(dict(model=m,H=h,**r) for r in runs)
            with (raw/f'{m}-h{h}-sparse.csv').open() as f:all_layers=sorted({int(r['layer']) for r in csv.DictReader(f)})
            nlayer=len(all_layers)
            stock=median(native[m,h,str(layer)] for layer in all_layers)
            # The detailed trace accounted per role over one replicate. Only select
            # the cluster-0 CTA sampled in both methods; includes the two math WGs.
            cta='3' if int(h)==512 else '0'
            de=[r for r in detailed if r['model']==m and r['H']==h and r['cluster']=='0' and r['cta']==cta and r['role'] in ('1','2')]
            for i,phase in PHASES.items():
                t=bycode[str(i),]
                traced=median(float(r['kernel_span_us']) for r in t)
                if i==0:continue
                had=[r for r in runs if r['mode']==i]
                e2e=median(x['gpu_us'] for x in had)
                if i in (1,2,3):
                    ops=({'consumer_wait_K','consumer_wait_V'} if i==1 else {'consumer_scale_mask_silu_cast'} if i==2 else
                         {'consumer_PV_issue','consumer_PV_wait0','consumer_QK_issue','consumer_QK_wait0'})
                    subset=[r for r in de if r['op'] in ops]
                    # Sum equally weighted same-CTA per-WG layer means separately for history/candidate.
                    detailus={region:mean(sum(float(r['sum_us']) for r in z)
                          for z in groups([r for r in subset if r['region']==region],['rep','layer','role']).values())
                              for region in ('history','candidate')}
                else:detailus={'history':0,'candidate':0}
                v={region:mean(float(r[region+'_us']) for r in t) for region in ('history','candidate')}
                stages.append(dict(model=m,H=h,cta=cta,query_tile=4 if h=='512' else 7,mode=i,phase=phase,
                    sampled_wg_layers=len(t),sparse_history_us=v['history'],sparse_candidate_us=v['candidate'],
                    sparse_total_us=sum(v.values()),detail_history_us=detailus['history'] if i<4 else '',
                    detail_candidate_us=detailus['candidate'] if i<4 else '',detail_total_us=sum(detailus.values()) if i<4 else '',
                    same_experiment_native_host_us=control[h]['host_mean_ms']*1000,sparse_kernel_envelope_us=traced,
                    sparse_event_us=e2e,distinct_banks=len({r['rep']%8 for r in had})))
            sel=[r for r in s if int(r['mode']) in (1,2,3)]
            sparse_med=median(float(x['kernel_span_us']) for x in sel)
            detailed_med=float(cal[m,h]['median_layer_sampled_us'])
            sparse_host=observed[h]['host_mean_ms']*1000; stock_host=control[h]['host_mean_ms']*1000
            summary.append(dict(model=m,H=h,stock_same_job_mean_us=stock_host,sparse_no_phase_same_job_mean_us=sparse_host,
                no_phase_vs_stock_request_pct=100*(sparse_host/stock_host-1),untouched_kernel_nsight_us=stock,
                sparse_median_envelope_us=sparse_med,sparse_vs_nsight_pct=100*(sparse_med/stock-1),
                detailed_median_envelope_us=detailed_med,detailed_vs_nsight_pct=100*(detailed_med/stock-1),
                release_binary_sha256=control[h]['binary_sha256'],sparse_binary_sha256=observed[h]['binary_sha256']))
            ss={r['mode']:r for r in stages if r['model']==m and r['H']==h}
            ref=summary[-1]
            row=dict(model=m,H=h,query_tile=4 if h=='512' else 7,cta=cta,
                native_nsight_layer_us=stock,mode0_sparse_layer_us=median(float(r['kernel_span_us']) for r in bycode['0',]),
                sparse_active_layer_us=sparse_med,full_marker_layer_us=detailed_med)
            ntiles=int(h)//(128 if m=='S' else 64)+(5 if h=='512' else 8)*(1 if m=='S' else 2)
            one_pair=ss[4]['sparse_total_us']
            row['empty_pair_mean_ns_per_tile']=one_pair*1000/ntiles
            flags=[]
            for mode,keys,pairs in ((1,'stage_wait',2),(2,'pointwise',1),(3,'qk_pv',4)):
                sp=ss[mode]['sparse_total_us'];full=ss[mode]['detail_total_us']
                row[keys+'_sparse_us']=sp;row[keys+'_full_us']=full
                row[keys+'_full_minus_sparse_us']=full-sp
                row[keys+'_full_vs_sparse_pct']=100*(full/sp-1)
                row[keys+'_gross_empty_pair_floor_us']=one_pair*pairs
                if abs(full-sp)>one_pair*pairs:flags.append(keys)
            row['differences_larger_than_gross_timer_floor']=','.join(flags)
            compact.append(row)
    csvs(out/'six-case-phase-crosscheck.csv',compact)
    csvs(out/'sparse-phase-comparison.csv',stages);csvs(out/'sparse-probe-calibration.csv',summary)
    csvs(out/'sparse-lane-observations.csv.gz',allrows);csvs(out/'sparse-request-observations.csv',allruns)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('raw',type=Path);ap.add_argument('out',type=Path)
    a=ap.parse_args();main(a.raw,a.out)
