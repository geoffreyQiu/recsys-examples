"""Summarize within-graph A/B blocks and their timestamp-bracketed GPU telemetry."""
import csv
import gzip
import json
from pathlib import Path
import statistics as st
import sys
from analyze import csvfile,F
from verify_export import crossings

def main(study,out):
    rows=[];summ=[];armnames={F:'fetch','recompute':'recompute','local':'local'}
    for p in sorted((study/'order').glob('*.json.gz')):
        r=json.load(gzip.open(p));idx={k:r[k] for k in ('model','B','L')};s=dict(**idx,gpu=r['gpu'],kv_equal=r['kv_equal'],score_max_abs_vs_full=r['score_max_abs_vs_full'])
        assert r['kv_equal'] and r['scores_equal_local']
        localrows=[]
        for label,blk in r['blocks'].items():
            for arm,ar in blk['samples'].items():
                tel=blk['telemetry'][arm];clocks=tel['sm_mhz'];powers=tel['power_mw']
                rx=dict(**idx,block=label,mode=arm,n=len(ar),cpu_clock_samples=len(clocks),
                      sm_mhz_median=st.median(clocks) if clocks else None,
                      power_w_mean=st.mean(powers)/1e3 if powers else None)
                for i,name in enumerate(('host_us','gpu_event_us','start_event_and_pre_us','replay_call_us','post_us','record_and_wait_us')):
                    rx[name]=st.median(x[i] for x in ar)
                assert rx['n']>=8
                localrows.append(rx)
        rows.extend(localrows)
        for kind in ('blocked','rotate'):
            for arm,name in armnames.items():
                two=[a for a in localrows if a['mode']==arm and a['block'].startswith(kind)]
                assert len(two)==2
                for k in ('host_us','gpu_event_us','sm_mhz_median','power_w_mean'):
                    values=[a[k] for a in two if a[k] is not None]
                    s[f'{kind}_{name}_{k}']=st.mean(values) if values else None
            deltas=[next(t['host_us'] for t in localrows if t['block']==kind+'_'+j and t['mode']==F)-next(t['host_us'] for t in localrows if t['block']==kind+'_'+j and t['mode']=='recompute') for j in 'ab']
            s[kind+'_min_delta_us']=min(deltas);s[kind+'_max_delta_us']=max(deltas)
        summ.append(s)
    cs=[]
    by_shape={(v['model'],v['B'],v['L']):v for v in summ}
    for kind in ('blocked','rotate'):
        for row in crossings(summ,kind,(kind+'_fetch_host_us',kind+'_recompute_host_us')):
            for side in ('lower','upper'):
                record=by_shape[row['model'],row['B'],row[side+'_history']]
                for edge in ('min','max'):
                    row[side+'_repeat_'+edge+'_delta_us']=record[kind+'_'+edge+'_delta_us']
            row['repeat_signs_agree']=row['lower_repeat_min_delta_us']>0 and row['upper_repeat_max_delta_us']<=0
            cs.append(row)
    csvfile(out/'order_by_block.csv',rows);csvfile(out/'same_graph_order.csv',summ);csvfile(out/'order_crossings.csv',cs)
    print('same-graph order shapes',len(summ))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
