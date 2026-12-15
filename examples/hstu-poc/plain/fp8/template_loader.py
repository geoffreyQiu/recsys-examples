"""Load a measured producer template using a process-shared writable build cache."""
import fcntl
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / 'templates'


@lru_cache(None)
def load(producer):
    namespaces = {'bulkdual': 'gap_bulkdual', 'asyncstage': 'asyncstage'}
    namespace = namespaces[producer]
    dest = Path(os.environ['HPOC_PLAIN_CACHE']) / 'templates' / producer
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'source.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for source in (TEMPLATES / producer).iterdir():
            if source.suffix not in ('.py', '.cuh', '.inc'):
                continue
            path = dest / source.name
            data = source.read_bytes()
            if not path.is_file() or path.read_bytes() != data:
                tmp = path.with_suffix('.writing')
                tmp.write_bytes(data)
                tmp.replace(path)
    name = f'hpoc_template_{producer}'
    spec = importlib.util.spec_from_file_location(name, dest/'__init__.py', submodule_search_locations=[str(dest)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.binary_path = lambda threads=128: dest/'objects'/str(threads)/f'hpoc_wire{threads}_{namespace}.so'
    return mod
