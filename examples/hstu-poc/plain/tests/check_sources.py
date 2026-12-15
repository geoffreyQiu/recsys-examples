"""Reconstruct every selected kernel's input source tree and verify it against the H100 builds."""
import csv
import hashlib
import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from boundary import Boundary, backend as boundary_backend
from followup_dispatch import implementation, selected
from pinned import Pinned, backend as pinned_backend
from registers import load_bf16, parse_route
from shapes import BATCHES, MODELS, WAIT


def tree_hash(root):
    h = hashlib.sha256()
    for source in sorted(root.rglob('*')):
        if source.is_file():
            h.update(str(source.relative_to(root)).encode() + b'\0')
            h.update(hashlib.sha256(source.read_bytes()).digest())
    return h.hexdigest()


def generate_module(module):
    if isinstance(module, Boundary):
        return boundary_backend(module.geom, module.reg, module.fixed)
    if isinstance(module, Pinned):
        return pinned_backend(module.size, module.fraction, module.strategy, module.pattern)
    return module


def main():
    routes = {selected(m,b,h,mode) for m in MODELS for b in BATCHES
              for h in range(512,32769,128) for mode in WAIT}
    pairs = {parse_route(route)[1:] for route in routes}
    modules = [implementation(name) for name in sorted(routes)] + [load_bf16(*arm) for arm in sorted(pairs)]
    with Path(__file__).with_name('kernel-sources.csv').open() as file:
        expected = {row['binary']:row['native_sources_sha256'] for row in csv.DictReader(file)}
    examined = set()
    for module in modules:
        key = module.binary_path(128).name
        if key in examined:
            continue
        package = generate_module(module)
        prepare = importlib.import_module(package.__name__+'.prepare')
        with TemporaryDirectory(dir=os.environ['HPOC_PLAIN_CACHE']) as folder:
            actual = tree_hash(prepare.prepare(folder,128))
        if actual != expected[key]:
            raise ValueError(f'{key}: source {actual} differs from the archived H100 build {expected[key]}')
        examined.add(key)
    if examined != expected.keys():
        raise ValueError(f'Unverified binaries: {sorted(expected.keys()-examined)}')
    print(f'{len(examined)} H100 kernel source trees verified across {len(routes)} FP8 routes and {len(pairs)} BF16 register pairs.')


if __name__ == '__main__':
    main()
