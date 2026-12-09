"""Report measured and counterfactual margins side by side. Positive signed margins favor recompute."""
from pathlib import Path
from collections import Counter
from collections import defaultdict
import sys
from analyze import csvfile,F
from verify_export import read

def key(r):return r['model'],int(r['B']),int(r['L'])
def main(out):
    inputs=read(out/'cells.csv');trace={(key(r),r['mode']):r for r in read(out/'timelines_us.csv')}
    ideals={key(r):r for r in read(out/'ideal_controls.csv')}
    stock={key(r):r for r in read(out/'stock_ideal.csv')}
    kernels={(key(r),r['mode']):r for r in read(out/'kernel_groups.csv')}
    orders={key(r):r for r in read(out/'same_graph_order.csv')} if (out/'same_graph_order.csv').exists() else {}
    rows=[]
    for c in inputs:
        if not c['fetch_us']:continue
        k=key(c);f=trace[k,F];rc=trace[k,'recompute'];w=float(c['wire_floor_us']);r=float(c['recompute_us']);real=float(c['fetch_us'])
        traced=float(f['traced_total'])-float(rc['traced_total'])
        comp=[w-float(rc['traced_total']),float(f['issue_to_first_minus_wire']),float(f['bulk_excess_us']),float(f['after_last_pub'])]
        assert abs(sum(comp)-traced)<.001
        row=dict(model=k[0],B=k[1],L=k[2],physical_delta_us=real-r,wire_minus_recompute_us=w-r,
               payload_only_fraction_of_loss=max(0,w-r)/(real-r) if real>r else None,
               conservative_required_GBs=c['minimum_required_payload_GBs'],interior_GBs=f['interior_GBs'],
               trace_delta_us=traced,trace_wire_minus_recompute_us=comp[0],trace_first_publication_excess_us=comp[1],
               trace_bulk_excess_us=comp[2],trace_post_publication_us=comp[3],trace_spinning_layers=f['layers_spun'])
        i=ideals.get(k);o=orders.get(k)
        for arm,label in ((F,'fetch'),('recompute','recompute'),('local','local')):
            row[label+'_native_gpu_after_last_attention_us']=kernels[k,arm]['gpu_after_last_attention_us']
        if i:
            g=float(i['peak_wire_gpu_us'])-float(i['recompute_gpu_us'])
            tick=float(i['peak_wire_gpu_us'])-float(i['ready_gpu_us'])
            ctrl=float(i['ready_gpu_us'])-float(i['local_gpu_us'])
            row.update(ideal_gpu_delta_us=g,ideal_host_delta_us=float(i['peak_wire_host_us'])-float(i['recompute_host_us']),
                       ideal_wire_minus_all_ready_us=tick,all_ready_minus_local_control_us=ctrl)
        if o:
            for kind in ['blocked','rotate']:
                row[kind+'_same_graph_delta_us']=float(o[kind+'_fetch_host_us'])-float(o[kind+'_recompute_host_us'])
        if k in stock:
            v=stock[k]
            row['unchanged_attention_peak_minus_recompute_gpu_us']=float(v['peak_wire_gpu_us'])-float(v['recompute_gpu_us'])
            row['unchanged_attention_ready_minus_local_gpu_us']=float(v['ready_gpu_us'])-float(v['local_gpu_us'])
            row['unchanged_attention_median_last_tile_lateness_us']=v['median_final_tile_lateness_us']
        if real<=r:label='fetch faster in the physical primary measurement'
        elif w>r:label='payload alone exceeds measured recompute'
        elif i and float(f['layers_spun'])==0 and abs(tick)<max(5,.02*real):label='arrival hidden; cached forward and launch decide'
        elif i and g>0:label='payload alone leaves room; timed ideal delivery plus measured GPU work still loses'
        elif i:label='payload alone leaves room; timed ideal delivery can win; inspect repeat and order margins'
        else:label='payload alone leaves room; consult the paired host, kernel and publication traces'
        if real>r and w<=r and i and k in stock and (g>0)!=(row['unchanged_attention_peak_minus_recompute_gpu_us']>0):
            label='payload alone leaves room; independent peak-link controls give different winners'
        row['interpretation']=label
        rows.append(row)
    csvfile(out/'root_causes.csv',rows)
    matched=defaultdict(dict)
    for (k,mode),t in trace.items():
        begin=0.
        for name in ('pre_replay','graph_replay_call','post_replay','event_ctor','event_record','poll_until_complete'):
            dur=float(t[name]);matched[k,'host timeline',-1,name][mode]=(begin,dur,1);begin+=dur
    for row in read(out/'matched_kernel_ops.csv'):
        matched[key(row),'native GPU timeline',int(row['layer']),row['operation']][row['mode']]=(float(row['start_us']),float(row['duration_us']),1)
    for row in read(out/'cuda_host_calls.csv'):
        matched[key(row),'native host API, total',-1,row['name']][row['mode']]=(None,float(row['mean_cpu_us']),float(row['mean_calls']))
    for (k,mode),row in kernels.items():
        for field,val in row.items():
            if field.endswith('_count') and field[:-6]+'_us' in row and val:
                cat=field[:-6];matched[k,'native GPU category, total',-1,cat][mode]=(None,float(row[cat+'_us']),float(val))
    aligned=[]
    for (k,src,layer,name),arms in matched.items():
        outrow=dict(model=k[0],B=k[1],L=k[2],measurement=src,layer=layer,operation=name)
        for arm,label in ((F,'fetch'),('recompute','recompute'),('local','local')):
            start,dur,count=arms.get(arm,(None,None,None))
            outrow.update({label+'_start_us':start,label+'_duration_us':dur,label+'_count':count})
        if F in arms and 'recompute' in arms:
            outrow['fetch_minus_recompute_duration_us']=arms[F][1]-arms['recompute'][1]
        aligned.append(outrow)
    csvfile(out/'paired_breakdown.csv',aligned)
    print(dict(Counter(r['interpretation'] for r in rows)))
if __name__=='__main__':main(Path(sys.argv[1]))
