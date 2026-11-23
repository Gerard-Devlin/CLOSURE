"""Validate the locked runtime and optional external checkpoint hashes."""
import argparse
import json
from pathlib import Path

from .runtime import load_runtime, sha256


def check_checkpoint(path, suite):
    lock = json.loads(Path(__file__).with_name('checkpoints.lock.json').read_text())['oft'][suite]
    for name, digest in lock['sha256'].items():
        if sha256(path/name) != digest:
            raise ValueError(f'OFT checkpoint hash mismatch: {name}')
    print('Verified OFT checkpoint', suite, lock['revision'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime','libero','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--suite', default='libero_spatial')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if a.checkpoint:
        check_checkpoint(a.checkpoint.resolve(), a.suite)
    rt = load_runtime(a.runtime, a.libero, a.output, Path(__file__).with_name('sources.lock.json'))
    print('Verified OFT source lock and LIBERO:', rt.__name__, flush=True)
