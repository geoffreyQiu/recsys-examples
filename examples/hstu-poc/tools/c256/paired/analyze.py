"""Pair the reference grid, plain host-clock repeats, trace stages, and peak-wire counterfactual."""
import argparse
import csv
import gzip
import itertools
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

F='verbs.t4s.tile'
ARMS=(F,'recompute','local')
MED=st.median

def csvfile(path,rows):
    if not rows:return
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)

def baseline(root):
    grid=defaultdict(dict)
    for size in ('small','full'):
        for mode in ('recompute',F):
            path=root/'results/bf16/c256/transport'/f'{size}_{mode}.rank0.jsonl'
            for line in path.open():
                r=json.loads(line)
                if 'host_mean_ms' in r:
                    k=r['config'],r['B'],int(r['L'])
                    assert r['mode'] not in grid[k]
                    grid[k][r['mode']]=r
    return {k:g for k,g in grid.items() if F in g}

def trace_components(t,mode,meta,sol):
    h=t['host']; a=t['attn']; s=t['stages']; q=t['calls']
    # These pieces partition a request. Other clocks (posting, transfer) are parallel lanes.
    names=['issue_to_graph','embed_and_graph_start','uvqk','kv_scatter_and_attention_entry','attention_including_waits','finish','candidate_gather','head','graph_end','host_observe']
    stages=[h[0],t['g0'],s[0]]
    sums=[t['g0'],s[0]-t['g0'],0,0,0,0,s[-2]-s[-3],s[-1]-s[-2],t['g1']-s[-1],h[-1]-t['g1']]
    layers=[]
    for i,(beg,end,lastwait,nwait) in enumerate(a):
        prev=s[0] if i==0 else s[2*i]
        uv,fin=s[1+i*2:3+i*2]
        parts=[uv-prev,beg-uv,end-beg,fin-end]
        for j,v in enumerate(parts):sums[2+j]+=v
        layers.append(dict(layer=i,uvqk_begin_us=prev/1000,uvqk_end_us=uv/1000,
                      attention_begin_us=beg/1000,attention_end_us=end/1000,
                      last_spinning_wait_end_us=lastwait/1000 if lastwait is not None else None,
                      spin_markers=nwait,finish_end_us=fin/1000))
    assert abs(sum(sums)-h[-1])<1
    out={n:v/1000 for n,v in zip(names,sums)}
    out.update(traced_total=h[-1]/1000,pre_replay=(h[1]-h[0])/1000,
        graph_replay_call=(h[2]-h[1])/1000,post_replay=(q[0]-h[2])/1000,
        event_ctor=(q[1]-q[0])/1000,event_record=(q[2]-q[1])/1000,
        poll_until_complete=(h[-1]-q[2])/1000,
        first_attention=a[0][0]/1000,last_attention_end=a[-1][1]/1000,
        after_last_attention=(h[-1]-a[-1][1])/1000,graph_start_us=t['g0']/1000,graph_end_us=t['g1']/1000,
        layers_spun=sum(1 for r in a if r[2] is not None))
    if mode==F:
        cpu=t['cpu']; ev=sorted(cpu['ev'], key=lambda x:x[2])
        c,b,hist=meta['model'],meta['B'],meta['L']
        rows=meta['tile_rows']; byt=sol.kv_bytes(c,b,hist)
        layer_bytes=byt//len(a)
        latest=[0]*len(a)
        points=[]
        for l,step,when in ev:
            latest[l]=min(step*rows,hist)
            points.append((sum(latest)/hist*layer_bytes,when))
        assert points and abs(points[-1][0]-byt)<1
        first_time=points[0][1]; last=points[-1][1]
        samples=[next((p for p in points if p[0]>=fraction*byt),points[-1]) for fraction in (.1,.9)]
        dx=samples[1][0]-samples[0][0];dt=samples[1][1]-samples[0][1]
        out.update(worker_first_cqe=cpu['cqe0']/1000,first_publication=first_time/1000,last_publication=last/1000,
                   native_first_post_begin=cpu['post0']/1000,native_first_post_end=cpu['post1']/1000,
                   native_post_rest_end=cpu['post2']/1000 if cpu['post2'] else None,
                   worker_pick=cpu['pick']/1000,worker_end=cpu['end']/1000,split_inline_fraction=int(bool(cpu['post2'])),
                   issue_to_first_minus_wire=(first_time/1000-points[0][0]/sol.HW['nic']*1e6),
                   bulk_excess_us=(last-first_time)/1000-(byt-points[0][0])/sol.HW['nic']*1e6,
                   observed_first_bytes=points[0][0],
                   interior_GBs=dx/dt if dt>0 else None,last_pub_minus_wire=last/1000-byt/sol.HW['nic']*1e6,
                   after_last_pub=(t['host'][3]-last)/1000,attn_end_minus_last_pub=(a[-1][1]-last)/1000)
        chunks=math.ceil(hist/rows)*2*b
        out.update(tile_rows=rows,read_WRs=len(a)*chunks,chained_post_send_calls=len(a)*min(4,chunks),
                   contiguous_publications=len(points),progress_worker_span_us=(cpu['end']-cpu['pick'])/1000)
        assert abs(out['issue_to_first_minus_wire'] + out['bulk_excess_us'] + out['after_last_pub'] + byt/sol.HW['nic']*1e6 - out['traced_total'])<.001
        for i,l in enumerate(layers):
            le=[(k,ts) for ly,k,ts in ev if ly==i]
            assert le
            l['first_data_us']=le[0][1]/1000;l['all_data_us']=le[-1][1]/1000
    return out,layers

def flags(f,r,wire):
    if f<=r:return 'fetch ahead'
    if wire>r:return 'wire floor exceeds recompute'
    return 'wire floor leaves headroom'

def summarize(rows):
    return {key:st.mean(x[key] for x in rows if x[key] is not None) if any(x[key] is not None for x in rows) else None for key in rows[0]}

def main(root,study,out):
    sys.path.insert(0,str(root/'tools'))
    import sol
    out.mkdir(exist_ok=True,parents=True)
    old=baseline(root)
    plan=json.loads((study/'plan.json').read_text())
    other=study/'extra-order.json'
    extra=json.loads(other.read_text()) if other.exists() else []
    rows=[];details=[];host=[];perlayer=[];confirm=[];counter=[];model_ops=[]
    for c,b,l in sorted(set(old)|{tuple(x) for x in plan['focus']+plan.get('fine',[])+extra}):
        k=c,b,l; idx=dict(model=c,B=b,L=l)
        byt=sol.kv_bytes(*k);wire=byt/sol.HW['nic']*1e6
        roof=sol.sol_fetch(*k)[0]*1e6
        original_lat=dict(sol.LAT)
        try:
            sol.LAT.update(t_in=0,t_out=0,t_rdma=0)
            zero=sol.sol_fetch(*k)[0]*1e6
            zero_rc=sol.sol_recompute(*k)*1e6
        finally:sol.LAT.update(original_lat)
        row=dict(**idx,bytes=byt,peak_payload_GBs=sol.HW['nic']/1e9,wire_floor_us=wire,
                 gpu_nic_roofline_us=roof,zero_fixed_cost_roofline_us=zero,
                 recompute_zero_fixed_cost_roofline_us=zero_rc,recompute_roofline_us=sol.sol_recompute(*k)*1e6)
        for label,ops in (('fetch',sol.ops_fetch(*k)),('recompute',sol.ops_recompute(*k))):
            row[label+'_tensor_flops']=sum(o['flops'] for o in ops)
            for o in ops:
                model_ops.append(dict(**idx,workflow=label,layer=o['layer'],operation=o['name'],tensor_flops=o['flops'],
                    modeled_HBM_bytes=o['hbm'],sfu_ops=o['sfu'],fp32_instructions=o['fp32'],limiting_resource=o['bound'],
                    modeled_duration_us=o['t']*1e6))
        row['tensor_flops_saved_per_remote_byte']=(row['recompute_tensor_flops']-row['fetch_tensor_flops'])/byt
        if k in old:
            for arm in ARMS:
                row['published_'+arm+'_us']=old[k][arm]['host_mean_ms']*1000
            assert old[k][F]['bytes']==byt and old[k][F]['check_bad_words']==0
            row['published_class']=flags(row['published_'+F+'_us'],row['published_recompute_us'],wire)
        groups=defaultdict(dict)
        for phase in ('grid','confirm1','confirm2','fine','order-extra'):
            envs=[]
            for arm in ARMS:
                p=study/'measurements'/phase/f'{c}-{b}-{l}-{arm}.json.gz'
                if not p.exists():continue
                with gzip.open(p) as z: gg=json.load(z)
                assert (gg['model'],gg['B'],gg['L'],gg['mode'])==(*k,arm)
                assert gg['isolated'] and gg['clock']=='host' and len(gg['host_samples_ms'])==gg['n']
                assert math.isclose(st.mean(gg['host_samples_ms']),gg['host_mean_ms'])
                if arm==F:assert gg['bytes']==byt and gg['check_bad_words']==0
                envs.append(gg['environment']['gpu'])
                groups[phase][arm]=gg
            if envs:assert len(set(envs))==1
        if any(set(g)!=set(ARMS) for g in groups.values()):
            groups={p:g for p,g in groups.items() if set(g)==set(ARMS)}
        if groups:
            for phase,g in groups.items():
                f=g[F]['host_mean_ms']*1000;r=g['recompute']['host_mean_ms']*1000
                confirm.append(dict(**idx,phase=phase,gpu=g[F]['environment']['gpu'],
                        fetch_us=f,recompute_us=r,local_us=g['local']['host_mean_ms']*1000,
                        fetch_n=g[F]['n'],recompute_n=g['recompute']['n'],local_n=g['local']['n'],
                        delta_us=f-r,wire_minus_recompute_us=wire-r,
                        fetch_p50_us=1000*g[F]['host_p50_ms'],recompute_p50_us=1000*g['recompute']['host_p50_ms']))
            f_runs=[g[F]['host_mean_ms']*1000 for g in groups.values()]
            r_runs=[g['recompute']['host_mean_ms']*1000 for g in groups.values()]
            f,r=MED(f_runs),MED(r_runs)
            row.update(fetch_us=f,recompute_us=r,local_us=MED([g['local']['host_mean_ms']*1000 for g in groups.values()]),
                       delta_us=f-r,wire_minus_recompute_us=wire-r,residual_above_wire_us=f-wire,
                       minimum_required_payload_GBs=byt/(r*1000),fresh_class=flags(f,r,wire),
                       min_paired_delta_us=min(x-y for x,y in zip(f_runs,r_runs)),max_paired_delta_us=max(x-y for x,y in zip(f_runs,r_runs)),
                       run_blocks=len(groups))
            for arm in ARMS:
                traces=[];layers=defaultdict(list)
                for phase,g in groups.items():
                    gg=g[arm]
                    for tl in gg['timeline']:
                        measures,ll=trace_components(tl,arm,gg,sol)
                        traces.append(measures)
                        for lr in ll:layers[lr['layer']].append(lr)
                s=summarize(traces)
                details.append(dict(**idx,mode=arm,trace_count=len(traces),**s))
                for i,ll in sorted(layers.items()):perlayer.append(dict(**idx,mode=arm,**summarize(ll)))
        ip=study/'ideal'/f'{c}-{b}-{l}.json'
        if ip.exists():
            ideal=json.loads(ip.read_text())
            assert ideal['last_deadline_ns']==round(wire*1000)
            entry=dict(**idx,gpu=ideal['gpu'],rows=ideal['rows'],step_count=ideal['steps'])
            for m,v in ideal['modes'].items():
                entry[m+'_gpu_us']=MED(v['gpu_us'])
                entry[m+'_host_us']=MED(v['host_us'])
                entry[m+'_gpu_lo_us']=min(v['gpu_us'])
                entry[m+'_gpu_hi_us']=max(v['gpu_us'])
                entry[m+'_score_absmax_vs_full']=v['output_abs_max_vs_full']
            counter.append(entry)
            row.update(ideal_tile_gpu_us=entry['peak_wire_gpu_us'],ideal_ready_gpu_us=entry['ready_gpu_us'],
                       same_inputs_recompute_gpu_us=entry['recompute_gpu_us'],ideal_minus_matched_rc_gpu_us=entry['peak_wire_gpu_us']-entry['recompute_gpu_us'])
        rows.append(row)
    csvfile(out/'cells.csv',rows);csvfile(out/'run_blocks.csv',confirm)
    csvfile(out/'timelines_us.csv',details);csvfile(out/'layers_us.csv',perlayer);csvfile(out/'ideal_controls.csv',counter)
    csvfile(out/'modeled_operations.csv',model_ops)
    print('grid rows',len(rows),'arm timelines',len(details),'ideal',len(counter))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['root','study','out']:ap.add_argument(k,type=Path)
    a=ap.parse_args();main(a.root,a.study,a.out)
