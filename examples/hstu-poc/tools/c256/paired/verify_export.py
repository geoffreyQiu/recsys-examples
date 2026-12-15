"""Export matched-input checks, measured crossing brackets, and audit metadata."""
import csv,gzip,json,statistics as st,sys
from collections import defaultdict,Counter
from pathlib import Path
from analyze import csvfile,F

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def get(r,k):return float(r[k]) if r.get(k) else None
def crossings(rows,source,which):
    out=[]
    for (c,b),g in group(rows).items():
        pts=[]
        for r in g:
            f=get(r,which[0]);a=get(r,which[1])
            if f is not None and a is not None:pts.append((int(r['L']),f-a))
        for (l0,d0),(l1,d1) in zip(pts,pts[1:]):
            if d0>0 and d1<=0 and l0>=4096:
                out.append(dict(model=c,B=b,source=source,lower_history=l0,upper_history=l1,lower_fetch_minus_recompute_us=d0,
                           upper_fetch_minus_recompute_us=d1,linear_interpolation_tokens=l0+(l1-l0)*d0/(d0-d1)))
    return out
def group(rows):
    d=defaultdict(list)
    for r in rows:d[r['model'],int(r['B'])].append(r)
    for g in d.values():g.sort(key=lambda r:int(r['L']))
    return d
def main(study,out,strict):
    plan=json.loads((study/'plan.json').read_text())
    cells=read(out/'cells.csv');timings=read(out/'timelines_us.csv');blocks=read(out/'run_blocks.csv')
    actual=[]
    for p in sorted((study/'matched_inputs').glob('*.json')):
        r=json.loads(p.read_text());host=r['host_us'];gpu=r['gpu_event_us']
        assert r['kv_equal'] and r['scores_equal_local']
        assert len(host[F])==len(host['local'])==len(host['recompute'])
        a={k:r[k] for k in ('model','B','L','gpu','job','node','kv_equal','scores_equal_local','score_max_abs_vs_full','score_mean_abs_vs_full','score_bit_equal_fraction_vs_full','all_score_count')}
        for arm,name in [(F,'fetch'),('recompute','recompute'),('local','local')]:
            a[name+'_us']=st.median(host[arm]);a[name+'_host_mean_us']=st.mean(host[arm]);a[name+'_event_us']=st.median(gpu[arm])
        delta=sorted(f-r for f,r in zip(host[F],host['recompute']))
        a['paired_gap_p10_us']=delta[round(.1*(len(delta)-1))]
        a['paired_gap_median_us']=st.median(delta)
        a['paired_gap_p90_us']=delta[round(.9*(len(delta)-1))]
        a['paired_fetch_slower']=sum(d>0 for d in delta)
        a['requests_per_mode']=len(host[F]);actual.append(a)
    csvfile(out/'matched_inputs.csv',actual)
    xs=crossings(cells,'original, untraced host mean',('published_'+F+'_us','published_recompute_us'))
    xs+=crossings(cells,'new, untraced host mean',('fetch_us','recompute_us'))
    xs+=crossings(actual,'same-input interleaved host median',('fetch_us','recompute_us'))
    xs+=crossings(cells,'ideal tile gate, GPU median',('ideal_tile_gpu_us','same_inputs_recompute_gpu_us'))
    csvfile(out/'crossings.csv',xs)
    ks=lambda r:(r['model'],int(r['B']),int(r['L']))
    allset={tuple(r) for r in plan['all']};control={tuple(r) for r in plan['focus']+plan.get('fine',[])}
    p=study/'order-shapes.json'
    order_controls={tuple(r) for r in json.loads(p.read_text())} if p.exists() else set()
    expected=allset|control|order_controls
    stock=[]
    for p in sorted((study/'publisher').glob('*.json')):
        row=json.loads(p.read_text())
        v={s:row[s] for s in ('model','B','L','gpu','job','rows','steps')}
        for arm,values in row['modes'].items():
            assert values['max_abs_score_vs_full']==0
            for source in ('host_us','gpu_us'):
                v[arm+'_'+source]=st.median(values[source])
            if arm=='peak_wire':
                v['median_worst_tile_lateness_us']=st.median(values['largest_tile_delay_us'])
                v['worst_tile_lateness_us']=max(values['largest_tile_delay_us'])
                v['median_final_tile_lateness_us']=st.median(values['last_tile_delay_us'])
                v['min_final_tile_lateness_us']=min(values['last_tile_delay_us'])
            v[arm+'_replays']=len(values['gpu_us'])
            v[arm+'_gpu_p10_us']=sorted(values['gpu_us'])[round(.1*(v[arm+'_replays']-1))]
            v[arm+'_gpu_p90_us']=sorted(values['gpu_us'])[round(.9*(v[arm+'_replays']-1))]
        stock.append(v)
    csvfile(out/'stock_ideal.csv',stock)
    nsys=read(out/'kernel_groups.csv')
    for t in timings:
        pieces=('issue_to_graph','embed_and_graph_start','uvqk','kv_scatter_and_attention_entry','attention_including_waits','finish','candidate_gather','head','graph_end','host_observe')
        assert abs(sum(float(t[k]) for k in pieces)-float(t['traced_total']))<.001
        ht=('pre_replay','graph_replay_call','post_replay','event_ctor','event_record','poll_until_complete')
        assert abs(sum(float(t[k]) for k in ht)-float(t['traced_total']))<.001
    # Node-level profiles should have exactly one attention kernel per layer in all three workflows.
    for r in nsys:assert int(float(r['HSTU attention_count'])) == {'M':8,'S':3,'L':8}[r['model']]
    orig=[r for r in cells if ks(r) in allset]
    def counts(rs,phase):
        cnt=Counter()
        for r in rs:
            a=get(r,'published_'+F+'_us' if phase=='orig' else 'fetch_us')
            t=get(r,'published_recompute_us' if phase=='orig' else 'recompute_us')
            if a is None or t is None:continue
            w=get(r,'wire_floor_us')
            cnt['cells']+=1
            if a>t:
                cnt['loss']+=1
                if w>t:cnt['wire_proof']+=1
                if w>1.01*t:cnt['wire_proof_with_1pct_margin']+=1
                if float(r['bytes'])/50000>t:cnt['wire_proof_at_raw_50GBs']+=1
                if w<=t:cnt['wire_headroom']+=1
                if a>t*1.0046:cnt['loss_outside_old_noise_band']+=1
        return dict(cnt)
    report=dict(shapes=len(expected),historical=counts(orig,'orig'),fresh_original_grid=counts(orig,'fresh'),
        by_model={c:{phase:counts([r for r in orig if r['model']==c],phase) for phase in ('orig','fresh')} for c in 'SML'},
        order_controls=len(order_controls),focus=len(plan['focus']),fine_extra=len(plan.get('fine',[])),matched_inputs=len(actual),
        ideal_controls=len(read(out/'ideal_controls.csv')),trace_arms=len(timings),nsys_arms=len(nsys),
        gpu_uuids=sorted({r['gpu'] for r in blocks}),plain_requests=sum(int(r[k]) for r in blocks for k in ('fetch_n','recompute_n','local_n')),
        traced_requests=sum(int(r['trace_count']) for r in timings),
        kernel_ordinals=sum(float(r['node_count']) for r in nsys),successful_fetch_checks=len(blocks))
    flips=[]
    for r in orig:
        if not r.get('delta_us'):continue
        before=float(r['published_'+F+'_us'])-float(r['published_recompute_us'])
        after=float(r['delta_us'])
        if (before>0)!=(after>0):
            flips.append(dict(model=r['model'],B=int(r['B']),L=int(r['L']),original_fetch_minus_recompute_us=before,
                        fresh_fetch_minus_recompute_us=after))
    report['original_grid_winner_changes']=flips
    if strict:
        assert len({ks(r) for r in cells})==len(expected) and {ks(r) for r in actual}==control
        residual={ks(r) for r in cells if r.get('fresh_class')=='wire floor leaves headroom'}
        assert {ks(r) for r in read(out/'ideal_controls.csv')}==control|order_controls|residual
        assert all(len(a)==3*len(expected) and {ks(r) for r in a}==expected for a in [timings,nsys])
        assert len(report['gpu_uuids'])==1
        assert {r['gpu'] for r in actual}==set(report['gpu_uuids'])
        assert {ks(r) for r in blocks if r['phase']=='grid'}==allset
        expected_brackets={(c,b) for c in 'SML' for b in (1,2,4,8,16,32)}
        for prefix in ('original,','new,'):
            assert {(z['model'],int(z['B'])) for z in xs if z['source'].startswith(prefix)}==expected_brackets
        order_rows=read(out/'same_graph_order.csv')
        assert {ks(r) for r in order_rows}==order_controls and all(r['kv_equal']=='True' for r in order_rows)
        assert {r['gpu'] for r in order_rows}==set(report['gpu_uuids'])
        order_native=read(out/'order-native/kernel_groups.csv')
        native_set={('M',1,4096),('M',1,14336),('M',8,14336)}
        assert {(ks(r),r['mode']) for r in order_native}=={(k,t+'-'+m) for k in native_set for t in ('blocked','rotate') for m in (F,'local','recompute')}
        for model,b,h in native_set:
            rr=json.loads((study/'order_profiles'/f'{model}-{b}-{h}.json').read_text())
            assert rr['kv_equal'] and rr['scores_equal_local'] and rr['gpu'] in report['gpu_uuids']
        assert all('relay' not in r['demangled'].lower() for r in read(out/'symbols.csv'))
        report['native_order_arms']=len(order_native)
        report['controls_max_score_abs_vs_recompute']=max(float(r['score_max_abs_vs_full']) for r in actual+order_rows)
        assert all(r['gpu'] in report['gpu_uuids'] for r in read(out/'ideal_controls.csv'))
        obs_cases={ks(r) for r in cells if r.get('published_class')=='wire floor leaves headroom'}
        assert obs_cases|{('M',1,4096)} <= {ks(r) for r in stock}
        assert all(r['gpu'] in report['gpu_uuids'] for r in stock)
        report['stock_attention_ideal_controls']=len(stock)
        report['ordered_cuda_host_arms']=len({(ks(r),r['mode']) for r in read(out/'cuda_host_timeline.csv')})
        assert report['ordered_cuda_host_arms']==len(nsys)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]),'--strict' in sys.argv)
