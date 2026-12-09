"""One browsable dossier per measured shape. Values are derived from the exported CSVs."""
import csv,gzip,json,sys
from pathlib import Path
from collections import defaultdict

def main(out):
    def read(name):
        p=out/name
        if not p.exists():return []
        with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
            return [{k:parse(v) for k,v in row.items()} for row in csv.DictReader(f)]
    cases={}
    for r in read('cells.csv'):
        cases[key(r)]=dict(cell=r,trace={},layers=defaultdict(list),kern={},calls=defaultdict(list),apiseq=defaultdict(list),nodes=defaultdict(list),blocks=[])
    for file,tag in [('timelines_us.csv','trace'),('layers_us.csv','layers'),('kernel_groups.csv','kern'),('cuda_host_calls.csv','calls'),('cuda_host_timeline.csv','apiseq'),('same_graph_order.csv','order'),('kernels.csv.gz','nodes'),('run_blocks.csv','blocks'),('matched_inputs.csv','matched'),('ideal_controls.csv','ideal'),('stock_ideal.csv','stock')]:
        for r in read(file):
            d=cases[key(r)]; m=r.get('mode')
            clean={k:v for k,v in r.items() if k not in ('model','B','L','mode') and v is not None}
            if tag in ('trace','kern'):d[tag][m]=clean
            elif tag in ('ideal','matched','order','stock'):d[tag]=clean
            elif tag=='blocks':d[tag].append(clean)
            else:d[tag][m].append(clean)
    data=json.dumps(cases,separators=(',',':')).replace('</','<\\/')
    syms=json.dumps({r['symbol_id']:r['demangled'] for r in read('symbols.csv')}).replace('</','<\\/')
    text=(Path(__file__).with_name('casebook-template.html').read_text()
          .replace('/*CASE-DATA*/',data).replace('/*SYMBOLS*/',syms))
    (out/'casebook.html').write_text(text)
def parse(v):
    if v=='':return None
    try:return float(v) if ('.' in v or 'e' in v.lower()) else int(v)
    except (TypeError,ValueError):return v
def key(r):return f"{r['model']}-{r['B']}-{r['L']}"
if __name__=='__main__':main(Path(sys.argv[1]))
