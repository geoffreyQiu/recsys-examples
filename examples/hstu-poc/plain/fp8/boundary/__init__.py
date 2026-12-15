"""Whole-token KV sharing at aligned set boundaries, with one native queue per geometry."""
import fcntl
import importlib.util
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BUILD = Path(os.getenv('FP8_BOUNDARY_BUILD', HERE.parent / 'build' / 'boundary'))
NAMES = re.compile(r'bd-(fit|grid|fitm|gridm|fix|gfix)-(64|128|256|512|1024|2048|4096)-(prefix|suffix|tail|head|all|none|half|lasthalf|threequarters|lastquarters|middle|edge|tailkeep|headkeep)')
def parse(name):
    match = NAMES.fullmatch(name)
    if not match:
        raise ValueError(f'Unknown boundary policy {name}')
    geom, unit, rule = match.groups()
    if geom in ('fix','gfix') and rule not in ('prefix','suffix','tail','head','headkeep','tailkeep','all','none'):
        raise ValueError('Unrecognized compile-time tile rule: '+rule)
    return geom, int(unit), rule


@dataclass(frozen=True)
class Plan:
    rows: int
    tiles: int
    first: int
    stop: int
    period_mask: int = 1023
    inverse: bool = False

    def shared(self, tile):
        return (self.first <= (tile & self.period_mask) < self.stop) != self.inverse

    @property
    def mask(self):
        return self.first | (self.stop<<10) | (self.period_mask<<20) | (int(self.inverse)<<30)

    @property
    def shared_tiles(self):
        return sum(map(self.shared, range(self.tiles)))

    @property
    def runs(self):
        selected = [i for i in range(self.tiles) if self.shared(i)]
        runs = []
        for i in selected:
            if runs and runs[-1][1] == i*self.rows:
                runs[-1][1] += self.rows
            else:
                runs.append([i*self.rows,(i+1)*self.rows])
        return runs


@lru_cache(maxsize=4096)
def plan(name, history, rows):
    geom, unit, rule = parse(name)
    if rows not in (64,128) or not 0 < history <= 32768 or history%rows or unit%rows:
        raise ValueError(f'Boundary history must consist of full native planes: H={history}, rows={rows}')
    tiles, stride = history//rows, unit//rows
    rem = tiles%stride
    full = tiles-rem
    intervals = dict(prefix=(0,full), suffix=(rem,tiles), tail=(full,tiles), head=(0,rem),
                     all=(0,tiles), none=(0,0), middle=(rem//2,rem//2+full),
                     tailkeep=(0,max(0,tiles-stride)), headkeep=(min(tiles,stride),tiles))
    if rule in intervals:
        return Plan(rows,tiles,*intervals[rule])
    if rule=='edge':
        return Plan(rows,tiles,rem//2,rem//2+full,inverse=True)
    cuts = dict(half=(0,stride//2),lasthalf=(stride//2,stride),
                threequarters=(0,max(1,stride*3//4)),lastquarters=(stride//4,stride))
    return Plan(rows,tiles,*cuts[rule],period_mask=stride-1)


@lru_cache(maxsize=None)
def backend(geom,reg=24,fixed=None):
    """Reuse the validated queued producer and specialize its two matching tile predicates."""
    from cluster import generate, replace, STRATEGIES
    import pinned
    fitted=geom in ('fit','fitm','fix')
    name = 'bdq'+geom+(f'r{reg}' if reg!=24 else '')+('u'+str(fixed[0])+fixed[1] if fixed else '')
    dest = BUILD/name
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with TemporaryDirectory(dir=dest) as folder:
            staged = Path(folder)
            generate(staged)
            for filename in ('lower.py','pushq.inc','onewave.py'):
                (staged/filename).write_bytes((Path(pinned.__file__).parent/filename).read_bytes())
            (staged/'bound_native.py').write_bytes((HERE/'bound_native.py').read_bytes())
            if fixed or geom.endswith('m'):
                (staged/'secondary.py').write_bytes((HERE/'secondary.py').read_bytes())
            if geom.endswith('m'):
                import mathdecode
                (staged/'convert.inc').write_bytes((Path(mathdecode.__file__).parent/'convert.inc').read_bytes())
            for filename in ('matched.py','prepare.py'):
                p=staged/filename
                source=replace(p.read_text(),'hpoc_wire{threads}_dsm','hpoc_wire{threads}_'+name)
                if filename=='prepare.py':
                    anchor='    patch_native(root, dest)'
                    source=replace(source,anchor,anchor+'\n    from .lower import specialize\n'
                                   f'    specialize(root, 8, 8, {STRATEGIES.index("push")}, queued=True, fitted={fitted})\n'
                                   '    from .bound_native import bounds\n    bounds(root)')
                    if reg!=24:
                        source=replace(source,'    bounds(root)',f'    bounds(root)\n    from registers import patch_native_source\n    patch_native_source(root, {reg})')
                    if geom.endswith('m'):
                        source=replace(source,'    bounds(root)','    bounds(root)\n    from .secondary import math_private\n    math_private(root)')
                    if fixed:
                        source=replace(source,'    bounds(root)',f'    bounds(root)\n    from .secondary import fixed\n    fixed(root, {fixed[0]}, {fixed[1]!r})')
                p.write_text(source)
            for path in staged.iterdir():
                target=dest/path.name
                if not target.is_file() or path.read_bytes()!=target.read_bytes():
                    os.replace(path,target)
    key='hpoc_'+name
    spec=importlib.util.spec_from_file_location(key,dest/'__init__.py',submodule_search_locations=[str(dest)])
    module=importlib.util.module_from_spec(spec)
    sys.modules[key]=module
    spec.loader.exec_module(module)
    if reg!=24:
        from registers import quotas
        from localdecode import validate_register_pool
        module.binary_path=lambda threads=128: dest/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'
        validate_register_pool(module,reg,quotas('direct',reg)[1])
        sys.modules[key+'.matched'].build=module.build
    return module


class Boundary:
    def __init__(self,name,reg=24):
        self.name=name
        self.reg=reg
        self.geom,self.unit,self.rule=parse(name)
        self.fixed=(self.unit,self.rule) if self.geom in ('fix','gfix') else None

    def build(self,threads=128,verbose=False):
        if threads!=128: raise ValueError('Native matched pipeline requires 128 producer lanes')
        return backend(self.geom,self.reg,self.fixed).build(threads,verbose)

    def binary_path(self,threads=128):
        name='bdq'+self.geom+(f'r{self.reg}' if self.reg!=24 else '')+('u'+str(self.unit)+self.rule if self.fixed else '')
        return BUILD/name/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'

    def matched_attention(self,q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
        from cluster import _STATS, STRATEGIES
        batch=cu_q.numel()-1
        heads,dim=q.shape[-2:]
        shape=(heads,dim) in ((4,128),(4,256),(8,256))
        if (not shape or group!=1 or max_q!=1024 or max_k!=1024+history or q.shape[0]!=batch*max_q
                or k.shape[0]!=batch*max_k or num_targets is None):
            raise ValueError('Boundary queue requires uniform complete C1024 query-owner tiles and group-1 scales')
        if self.geom in ('fit','fitm','fix') and (heads!=4 or batch!=1):
            raise ValueError('The fitted geometry requires 32 query CTAs')
        pattern=plan(self.name,history,128 if dim==128 else 64)
        return backend(self.geom,self.reg,self.fixed).matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,
                    max_q,max_k,norm,cluster_size=8,fraction=pattern.mask,
                    method=STRATEGIES.index('push'),stats=_STATS.get(),**options)

    @contextmanager
    def telemetry(self,stats):
        from cluster import _STATS
        import torch
        if stats.dtype!=torch.int64 or not stats.is_cuda or stats.numel()!=5:
            raise ValueError('Expected five contiguous CUDA int64 counters')
        buffer=torch.zeros(35,device=stats.device,dtype=torch.int64) if self.geom in ('fit','fitm','fix') else stats
        token=_STATS.set(buffer.data_ptr())
        try: yield stats
        finally:
            _STATS.reset(token)
        if self.geom in ('fit','fitm','fix'):
            stats.copy_(buffer[:5])


@lru_cache
def load(name,reg=24):
    return Boundary(name,reg)
