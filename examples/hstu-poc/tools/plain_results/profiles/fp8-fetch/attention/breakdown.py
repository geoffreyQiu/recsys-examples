"""Additive phase means on longest-work owner lanes, plus independently measured helper and ready ranges."""
from pathlib import Path
import argparse
import csv
import gzip
from collections import defaultdict
from statistics import mean,median
from analyze import csvs,groups

def main(out):
    with gzip.open(out/'attention-range-events.csv.gz','rt',newline='') as f:
        es=list(csv.DictReader(f))
    for e in es:
        for k in ('H','rep','probed_cluster','layer','cta','rank','role','owner','tile','start_ns','end_ns','spin_count'):e[k]=int(e[k])
        e['duration_us']=float(e['duration_us'])
    summary=[];producers=[]; helper_stats=[]; counts=[]
    for (m,h),events in groups(es,['model','H']).items():
        q_target=4 if h==512 else 7
        owner_rows=[]
        for (rep,cl,layer,cta,role),items in groups((e for e in events if e['owner'] and e['role'] in (1,2)),['rep','probed_cluster','layer','cta','role']).items():
            owner_idx=(0 if cl==0 else 2+2*cl)+cta%8
            query_tile=7-owner_idx%8
            n=128 if m=='S' else 64
            qk=[e for e in items if e['op']=='consumer_QK_issue']
            pv=[e for e in items if e['op']=='consumer_PV_issue']
            actual={e['tile'] for e in qk}; actual_pv={e['tile'] for e in pv}
            expected_history=set(range(h//n))
            cand_start=0 if query_tile*128<=h else query_tile*128//n
            expected_candidates={h//n+i for i in range(cand_start,(query_tile+1)*128//n)}
            if actual!=expected_history|expected_candidates or actual_pv!=actual:
                raise ValueError((m,h,query_tile,'native measured tile walk',sorted(actual),'geometry',sorted(expected_history|expected_candidates)))
            counts.append(dict(model=m,H=h,rep=rep,layer=layer,cta=cta,sm=items[0]['sm'],warpgroup=role,query_tile=query_tile,
                head=owner_idx//8,history_pairs=len(expected_history),candidate_pairs=len(expected_candidates),
                fully_masked_candidate_pairs=len(expected_candidates)-128//n,verified_against_native_geometry=True))
            if query_tile!=q_target:continue
            parts=defaultdict(float); by_region=defaultdict(float)
            for e in items:
                op=e['op'];d=e['duration_us']
                phase=('stage_wait' if op in ('consumer_wait_K','consumer_wait_V') else
                       'qk' if op in ('consumer_QK_issue','consumer_QK_wait0') else
                       'pv' if op in ('consumer_PV_issue','consumer_PV_wait0') else
                       'silu' if op=='consumer_scale_mask_silu_cast' else
                       'schedule' if op=='consumer_QK_scheduler' else
                       'private' if op.startswith('private_expand') else '')
                if not phase:raise ValueError(op)
                parts[phase]+=d;by_region[e['region']+'_'+phase]+=d
            first=min(e['start_ns'] for e in items);last=max(e['end_ns'] for e in items)
            span=(last-first)/1000;all_parts=sum(parts.values())
            if all_parts>span+1e-6:raise ValueError((span,all_parts,'overlapping source ranges on one math WG'))
            parts['between']=span-all_parts;parts['span']=span
            for k in ('private','silu','stage_wait','qk','pv','schedule'):parts[k]+=0
            owner_rows.append({**parts,**{r+'_'+k:by_region[r+'_'+k] for r in ('history','candidate') for k in ('stage_wait','pv','qk','silu','private')}})
        summary.append(dict(model=m,H=h,query_tile=q_target,sampled_longest_work_wgs=len(owner_rows),
                            **{k+'_us':mean(x[k] for x in owner_rows) for k in owner_rows[0]}))
        ready=[e for e in events if e['op']=='owner_ready_read'];spins=[e for e in ready if e['spin_count']>1]
        producers.append(dict(model=m,H=h,owner_tag_reads=len(ready),multiple_poll_count=len(spins),
                              mean_tag_read_us=mean(r['duration_us'] for r in ready),median_tag_read_us=median(r['duration_us'] for r in ready),
                              tag_read_p95_us=sorted(e['duration_us'] for e in ready)[int(.95*len(ready))],
                              avg_repeat_poll_us=mean(r['duration_us'] for r in spins) if spins else 0))
        gate_batches=groups([e for e in events if e['op'].startswith('helper_')],['rep','probed_cluster','layer','cta','tile','plane'])
        hs=[]
        for key,ee in gate_batches.items():
            byname={e['op']:e for e in ee}
            gt=byname['helper_gate'];dec=byname['helper_load_convert_store']
            if len(byname)!=len(ee):raise ValueError('Duplicate helper range')
            ready=byname['helper_first_ready']['start_ns'];retired=byname['helper_first_retired']['start_ns']
            hs.append(dict(gate=gt['duration_us'],decode=dec['duration_us'],first_ready=(ready-gt['start_ns'])/1000,
                first_retired=(retired-gt['start_ns'])/1000,
                dsm=mean(e['duration_us'] for e in ee if e['op'].startswith('helper_DSM_issue_'))))
        helper_stats.append(dict(model=m,H=h,panels=len(hs),
            **{k+'_median_us':median(r[k] for r in hs) for k in hs[0]},**{k+'_mean_us':mean(r[k] for r in hs) for k in hs[0]}))
    csvs(out/'verified-qk-pv-tile-issues.csv.gz',counts)
    csvs(out/'longest-work-owner-breakdown.csv',summary)
    csvs(out/'physical-owner-rdma-reads.csv',producers)
    csvs(out/'helper-panel-breakdown.csv',helper_stats)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path);main(ap.parse_args().out)
