"""Render the serving report from completed two-node measurements."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import tarfile

from analyze_serving import LENGTHS, MODELS, write_csv


def rate(x):
    return f'{float(x):,.1f}' if x else '—'


def report(data, out):
    def read_csv(name):
        with (out / name).open() as f:
            return list(csv.DictReader(f))
    rows = read_csv('capacity_by_target.csv')
    points = read_csv('capacity_breakpoints.csv')
    runs = read_csv('confirmation_runs.csv')
    cells = [(m, l) for m in MODELS for l in LENGTHS]
    for m, l in cells:
        if not (data / f'{m}-{l}' / 'complete.json').exists():
            raise RuntimeError(f'{m} {l} is incomplete')
    targets = {(r['model'], int(r['tokens']), r['mode'], float(r['p99_target_ms'])): r for r in rows}
    head = [r for r in runs if r['mode'] == 't4s']
    fused = [r for r in runs if r['mode'] == 'fused']
    def tr(m, l, mode, t):
        return targets[m,l,mode,t]['stable_req_s']
    def cell(m, l, mode):
        return [r for r in points if (r['model'],int(r['tokens']),r['mode']) == (m,l,mode)]
    parts = [
        '# HSTU serving throughput with remote KV storage',
        'Each arrival represents one user scoring 256 candidates. The inference GPU fetches '
        'the user’s full cached history from remote host memory over InfiniBand. The curve gives '
        'the highest measured completion rate that met each p99 latency budget in a majority of five runs '
        'with zero observed request errors in every qualifying run.',
        '![Stable requests per second versus p99 latency target for S, M and L](serving_capacity.png)',
        'Dots mark the tightest measured p99 budget with a qualifying load. A blank entry means none of the '
        'tested loads qualified. Each horizontal segment uses the same measured operating point until a faster '
        'one qualifies. Rates are per inference GPU and its matched NIC.',
        '## Measured capacity',
        '| Model | History tokens | Tightest supported p99 (ms) | 10 ms (req/s) | 100 ms (req/s) | 1 s (req/s) | 2 s (req/s) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for m,l in cells:
        ps = cell(m,l,'t4s')
        cutoff = min((float(p['p99_target_ms']) for p in ps),default=None)
        cut = f'{cutoff:.3f}' if cutoff is not None else '—'
        rates = ' | '.join(rate(tr(m,l,'t4s',t)) for t in (10,100,1000,2000))
        parts.append(f'| {m} | {l:,} | {cut} | {rates} |')
    def tally(rs):
        return (sum(int(r['sent']) for r in rs),sum(int(r['completed']) for r in rs),
                sum(int(r['errors'])>0 for r in rs),sum(r['stable']!='True' for r in rs))
    parts.extend(['## What limited the curves',
                  '| Serving path | Repeated runs | Requests sent / completed (including warm-up) | Runs with request errors | Runs outside stability bounds |',
                  '|---|---:|---:|---:|---:|'])
    for title,rs in [('Per-tile CPU verbs',head),('Whole-layer CPU verbs',fused)]:
        sent,done,bad,unstable = tally(rs)
        parts.append(f'| {title} | {len(rs):,} | {sent:,} / {done:,} | {bad:,} | {unstable:,} |')
    if all(int(r['errors'])==0 for r in head):
        parts.append('Every completed per-tile confirmation run recorded zero request errors. The lower ends of '
                     'the curves therefore mark where the measured p99 or stability criterion ceased to qualify. '
                     'The experiment did not observe a latency at which outputs started failing.')
    refined = [r for r in head if r['phase']=='refine']
    if refined:
        parts.append(f'The load refinement added {len(refined):,} per-tile runs. For the 10, 100 and 1,000 ms budgets, '
                     'each of two rounds tested the geometric midpoint between the highest qualifying offered rate and '
                     'its next tested neighbor when their ratio exceeded 1.15. Each new load used five seeds per policy '
                     'and a paired whole-layer control. These runs used a separate two-node allocation with the same '
                     'GPU/NIC indices. The resulting rates retain the same majority rule.')
    capped = sorted({(r['model'],int(r['tokens'])) for r in head if r['phase']=='cap'})
    if capped:
        labels = ', '.join(f'{m} at {l:,} tokens' for m,l in capped)
        parts.append(f'For {labels}, at least 1% of batches reached the cap of eight in a majority of repeats '
                     'at one or more high loads. Those loads also tested batch caps of four and sixteen at X=16, '
                     'with five seeds and both fetch paths. These policies are included in the capacity curves.')
    parts.extend(['## Per-tile and whole-layer waits at a 100 ms budget',
                  'The per-tile path publishes progress for each request and layer through GDRCopy. '
                  'The attention kernel waits directly on that progress before reading a tile. The control uses '
                  'the same CPU verbs transport with a GPU relay and a whole-layer wait. The control uses the '
                  'best screened per-tile policy at each load, so this compares a matched configuration with the '
                  'tuned per-tile envelope. Model, candidate IDs, arrival seeds, absolute offered rates and GPU/NIC '
                  'assignment are paired.',
                  '| Model | History tokens | Per-tile req/s | Whole-layer req/s | Per-tile X / batch cap | Observed mean batch at selected point |',
                  '|---|---:|---:|---:|---:|---:|'])
    for m,l in cells:
        best = targets[m,l,'t4s',100]
        config = f'{best["max_inflight"]} / {best["batch_cap"]}' if best['stable_req_s'] else '—'
        batch = f'{float(best["mean_batch"]):.2f}' if best['mean_batch'] else '—'
        parts.append(f'| {m} | {l:,} | {rate(best["stable_req_s"])} | {rate(tr(m,l,"fused",100))} | {config} | {batch} |')
    low_load = []
    capacity_deltas = []
    for m,l in cells:
        policy = json.loads((data/f'{m}-{l}'/'t4s'/'policy-0.01000.json').read_text())
        medians = []
        for mode in ('t4s','fused'):
            rs = [r for r in runs if r['model']==m and int(r['tokens'])==l and r['mode']==mode
                  and float(r['frac'])==.01 and int(r['x'])==policy['x'] and int(r['bmax'])==policy['bmax']
                  and r['stable']=='True' and int(r['errors'])==0]
            if len(rs)>=3:
                medians.append(median(float(r['p99']) for r in rs))
        if len(medians)==2:
            tile,whole = medians
            low_load.append(dict(model=m,tokens=l,max_inflight=policy['x'],batch_cap=policy['bmax'],
                per_tile_p99_ms=tile,whole_layer_p99_ms=whole,per_tile_p99_change_pct=100*(tile/whole-1)))
        tile,whole = tr(m,l,'t4s',100),tr(m,l,'fused',100)
        if tile and whole:
            capacity_deltas.append(100*(float(tile)/float(whole)-1))
    if low_load:
        write_csv(out/'low_load_p99.csv',low_load)
        ds = [r['per_tile_p99_change_pct'] for r in low_load]
        parts.append(f'At 1% offered load, per-tile waiting gave a lower median run p99 in {sum(d<0 for d in ds)} '
                     f'of {len(ds)} matched cases. The median relative change across cases was {median(ds):+.1f}%. '
                     'Each pair used the same X, batch cap and arrival seeds. '
                     '[Low-load p99 by case](low_load_p99.csv)')
    if capacity_deltas:
        parts.append(f'At 100 ms, the median change in supported throughput across {len(capacity_deltas)} cases '
                     f'was {median(capacity_deltas):+.1f}% for per-tile relative to whole-layer waiting. The '
                     f'case-level changes ranged from {min(capacity_deltas):+.1f}% to {max(capacity_deltas):+.1f}%. '
                     'These are differences on the measured load grid.')
    controls = []
    for m,l in cells:
        for frac in (.45,.90,.98):
            policy = json.loads((data/f'{m}-{l}'/'t4s'/f'policy-{frac:.5f}.json').read_text())
            x,b = policy['x'],policy['bmax']
            for label,px,pb in [('X=1',1,1),('B=1',x,1),('Auto',x,b)]:
                rs = [r for r in head if r['model']==m and int(r['tokens'])==l
                      and float(r['frac'])==frac and int(r['x'])==px and int(r['bmax'])==pb]
                if len(rs)!=5:
                    raise RuntimeError(f'incomplete {label} control at {m} {l} {frac}')
                controls.append(dict(model=m,tokens=l,offered_fraction=frac,offered_req_s=rs[0]['offered'],
                    policy=label,max_inflight=px,batch_cap=pb,
                    stable_error_free_runs=sum(r['stable']=='True' and int(r['errors'])==0 for r in rs),
                    total_runs=5,median_achieved_req_s=median(float(r['achieved']) for r in rs),
                    median_p99_ms=median(float(r['p99']) for r in rs),
                    median_mean_batch=median(float(r['mean_batch']) for r in rs)))
    write_csv(out/'concurrency_controls.csv',controls)
    parts.extend(['## In-flight requests and auto-batching',
        'At each matched load, X=1 admits one request through GPU completion. The B=1 control admits '
        'the screened number of concurrent requests and runs one at a time on the GPU. Auto uses the same '
        'X and enables server-side batching. The examples below use 90% of each cell’s calibrated ceiling. '
        'Each p99 is the median of five run-level p99s, including overloaded runs. The last column gives '
        'the number of stable, error-free runs for each policy in the same order.',
        '| Case | Offered req/s | Auto X / batch cap | X=1 p99 (ms) | B=1 p99 (ms) | Auto p99 (ms) | Auto mean batch | Stable runs (of 5) |',
        '|---|---:|---:|---:|---:|---:|---:|---|'])
    for m,l in [('S',1024),('M',4096),('L',32768)]:
        matched = [r for r in controls if r['model']==m and r['tokens']==l and r['offered_fraction']==.9]
        auto = matched[-1]
        lat = ' | '.join(f'{r["median_p99_ms"]:.2f}' for r in matched)
        n = ' / '.join(str(r['stable_error_free_runs']) for r in matched)
        parts.append(f'| {m}, {l:,} | {rate(auto["offered_req_s"])} | {auto["max_inflight"]} / {auto["batch_cap"]} | {lat} | {auto["median_mean_batch"]:.2f} | {n} |')
    parts.append('The [matched controls](concurrency_controls.csv) cover all 15 cells at 45%, 90% and 98% load. '
                 'When the screened policy selects X=1, the policies coincide.')
    parts.extend(['## Measurement',
        '- **Inputs.** Random-weight BF16 HSTU models S (3 layers, 512 hidden), M (8, 1,024) and L (8, 2,048). '
        'The CPU load generator schedules one arrival at a time inside the serving process. It draws '
        'Poisson arrival times conditional on a fixed request count in each window. The measured latency '
        'runs from scheduled arrival through queueing, remote fetch and GPU forward to host observation of completion. '
        'Each run includes the output check in the timed path. External RPC overhead is outside the timing.',
        '- **Serving.** X bounds requests admitted to ring slots through GPU completion. Additional arrivals wait '
        'in the FIFO and contribute to p99. When the GPU is idle it can start a single request immediately. It '
        'can combine consecutive slots into power-of-two batches up to the selected cap. Two batches can be outstanding on '
        'the GPU. Each case screens X ∈ {1, 2, 4, 8, 16}, subject to memory, with batching enabled or capped at one. '
        'A separate arrival seed screens at 45%, 88% and 100% of the lower of the NIC and resident-compute ceilings.',
        '- **Rates and repeats.** Twelve offered rates span 1%–103% of the estimated ceiling. Five arrival seeds '
        'confirm the shortlisted policies, with additional X=1 and batch-cap=1 controls at three loads. '
        'The throughput denominator includes the entire measured arrival window and time to drain its last completion. '
        'A run must drain all arrivals, achieve ≥97% of its offered rate, and limit second-half p99 growth to '
        'the larger of two nominal service intervals and 1% of the observation window. Windows run for at least '
        '5 s and target 220 measured requests, or 120 at the lightest load. Reported capacities are bounds on this finite load and policy grid.',
        '- **Acceptance.** At one load and policy, at least three of five runs must be stable, record zero errors '
        'and meet the stated p99 target. The reported rate is the third-highest completion rate among these same runs. '
        'A request may exceed the p99 budget and still return a correct output. Short sparse-load samples limit the precision of the tightest cutoffs.',
        '- **Correctness.** Histories alternate on every ring revolution. Every request’s BF16 output is compared '
        'with a precomputed forward using stock attention and a fully landed, byte-verified remote history. Each '
        'slot’s two histories must yield distinguishable outputs. A delayed-producer check poisons the slots and '
        'starts a consumer before posting any reads, including multi-user batches and slot reuse.',
        '- **Placement.** Two Eos DGX H100 nodes serve as inference and remote host-memory storage. Each lane uses '
        'one H100 and one paired NIC with four verbs queue pairs. Up to eight experiments run concurrently on separate '
        'GPU/NIC pairs, sharing node memory bandwidth and fabric. The curves measure this placement.',
        'The [full target table](capacity_by_target.csv), [exact step boundaries](capacity_breakpoints.csv) and '
        '[individual runs](confirmation_runs.csv) retain the selected concurrency, batch cap and observed run counts.'])
    # Preserve table rows and Markdown lists, separate normal paragraphs.
    md = []
    for p in parts:
        if md and not (p.startswith('|') and md[-1].startswith('|') or p.startswith('- ') and md[-1].startswith('- ')):
            md.append('')
        md.append(p)
    (out/'serving-study.md').write_text('\n'.join(md)+'\n')


def archive(data, out):
    # A single sequential copy can carry every seed, including failures, to a reader.
    name = out/'serving_observations.tar.gz'
    tmp = name.with_suffix('.tmp')
    with tarfile.open(tmp, 'w:gz', compresslevel=1) as f:
        for m in MODELS:
            for l in LENGTHS:
                case = f'{m}-{l}'
                f.add(data/case, arcname=f'data/{case}')
        for trace in sorted((data.parent/'logs').glob('*-gpu*-r0.log')):
            f.add(trace, arcname=f'logs/{trace.name}')
    tmp.replace(name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    report(args.data,args.output)
    archive(args.data,args.output)
