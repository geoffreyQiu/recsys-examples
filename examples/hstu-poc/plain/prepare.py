"""Materialize and verify the historical native/host inputs for the published measurements."""
import argparse
import fcntl
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE_COMMIT = '90b1aac05843f2916f626d658a3573ed7e9274c4'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_stock(base):
    target = base/'stock-input'/'attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp'
    if digest(target.read_bytes()) != 'da1a1f20ed3e0ec8ccb57f4ed65d34e56362cfe636ad447151eaf2bdf98ee0d3':
        raise ValueError(f'Unexpected stock attention input: {target}')


def prepare(poc, cache):
    entries = [line.split() for line in (HERE/'baseline.sha256').read_text().splitlines()]
    version = digest((HERE/'baseline.sha256').read_bytes() + (HERE/'bf16/stock.patch').read_bytes())[:16]
    base = cache/f'source-{version}'
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if base.exists():
            for _, expected, name in entries:
                if digest((base/name).read_bytes()) != expected:
                    raise ValueError(f'Cached measurement source changed: {base/name}')
            check_stock(base)
            return base
        with TemporaryDirectory(dir=cache) as tmpdir:
            tmp = Path(tmpdir)/'source'
            for original, expected, name in entries:
                source = poc/name
                data = source.read_bytes() if source.exists() else b''
                if digest(data) != original:
                    data = subprocess.check_output(['git', '-C', str(poc), 'show',
                        f'{BASE_COMMIT}:examples/hstu-poc/{name}'])
                if digest(data) != original:
                    raise ValueError(f'Pinned source unavailable: {name}')
                out = tmp/name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            subprocess.run(['patch', '--batch', '-p1', '-s', '-i', str(HERE/'baseline.patch')], cwd=tmp, check=True)
            for _, expected, name in entries:
                if digest((tmp/name).read_bytes()) != expected:
                    raise ValueError(f'Measurement source differs after applying hooks: {name}')
            # BF16 timed transport uses the original v6 attention. FP8 generators
            # use the same tree plus the dense benchmark's wait instrumentation.
            stock = tmp/'stock-input'
            shutil.copytree(tmp/'attn', stock/'attn')
            subprocess.run(['patch', '--batch', '-p1', '-s', '-i', str(HERE/'bf16/stock.patch')],
                           cwd=stock, check=True)
            check_stock(tmp)
            tmp.rename(base)
    return base


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--poc', type=Path, default=HERE.parent)
    cli.add_argument('--cache', type=Path, default=Path(os.getenv('HPOC_PLAIN_CACHE', HERE.parent/'build/plain')))
    args = cli.parse_args()
    print(prepare(args.poc.resolve(), args.cache.resolve()))
