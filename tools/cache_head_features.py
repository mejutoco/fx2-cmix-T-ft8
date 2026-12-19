#!/usr/bin/env python3
"""Cache fixed-backbone features from preregistered, disjoint component slices."""
import argparse
import array
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stream-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--train-length', type=int, default=262144)
    ap.add_argument('--confirmation-length', type=int, default=131072)
    ap.add_argument('--byte-stratified', action='store_true',
                    help='four train and four confirmation slices spaced by stream bytes, aligned to article starts')
    a = ap.parse_args()
    if min(a.train_length, a.confirmation_length) < 16384: ap.error('slices too short')
    root = Path(__file__).resolve().parents[1]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    binary = out / 'cmix'; shutil.copy2(root / '.local/bin/cmix-mac-baseline', binary)
    weights = root / 'models/6m-q4-fp32.tfwc2'
    stream = a.stream_dir.resolve() / 'ppmd-bytes.uint8'
    boundaries = array.array('i')
    boundaries.frombytes((a.stream_dir / 'article-boundaries.int32').read_bytes())
    if sys.byteorder != 'little': boundaries.byteswap()
    # Select offsets by article index, before seeing model losses. The two
    # confirmation sets are never passed to the optimizer or model selection.
    specs = [('train-0', boundaries[len(boundaries) // 8], a.train_length, 'train'),
             ('train-1', boundaries[3 * len(boundaries) // 8], a.train_length, 'train'),
             ('confirm-0', boundaries[5 * len(boundaries) // 8], a.confirmation_length, 'confirmation'),
             ('confirm-1', boundaries[7 * len(boundaries) // 8], a.confirmation_length, 'confirmation')]
    if a.byte_stratified:
        import bisect
        size = stream.stat().st_size
        def aligned(numerator, denominator):
            target = size * numerator // denominator
            return boundaries[max(0, bisect.bisect_right(boundaries, target) - 1)]
        specs = [('train-' + str(i), aligned(2 * i + 1, 8), a.train_length, 'train') for i in range(4)]
        specs += [('confirm-' + str(i), aligned(4 * i + 1, 16), a.confirmation_length, 'confirmation') for i in range(4)]
    ranges = sorted((offset, offset + n) for _, offset, n, _ in specs)
    if any(x[1] > y[0] for x, y in zip(ranges, ranges[1:])): raise ValueError('overlapping splits')
    manifest = dict(purpose='frozen-feature output-head training; component results only',
                    binary_sha256=sha(binary), weights_sha256=sha(weights),
                    stream_sha256=sha(stream), burnin_tokens=4096,
                    hutter_improvement_proven=False,
                    planned_slices=[dict(name=name, offset=offset, tokens=n, split=split) for name, offset, n, split in specs],
                    completed=[])
    def save(): (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    for name, offset, n, split in specs:
        folder = out / name; folder.mkdir()
        with stream.open('rb') as f: f.seek(offset); tokens = f.read(n)
        if len(tokens) != n or max(tokens) >= 205: raise ValueError('invalid token stream')
        payload = bytes(range(205)) + tokens
        payload += bytes((-len(payload)) % 256)
        (folder / 'fixture').write_bytes(payload)
        command = [str(binary), '--transformer-only', '--transformer', str(weights),
                   '--save-transformer-probs', str(folder / 'probs.f16'),
                   '--save-transformer-features', str(folder / 'features.u8'),
                   '-n', str(folder / 'fixture'), str(folder / 'ppmd-transport')]
        with (folder / 'encode.log').open('w') as log:
            subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = len(payload) + 5
        if (folder / 'features.u8').stat().st_size != rows * 193: raise ValueError('feature size')
        if (folder / 'probs.f16').stat().st_size != rows * 410: raise ValueError('probability size')
        record = dict(name=name, offset=offset, tokens=n, split=split, rows=rows,
                      fixture_sha256=sha(folder / 'fixture'), features_sha256=sha(folder / 'features.u8'),
                      probs_sha256=sha(folder / 'probs.f16'))
        manifest['completed'].append(record); save()
        print(json.dumps(record), flush=True)
    if sha(weights) != manifest['weights_sha256']: raise ValueError('weights changed')


if __name__ == '__main__': main()
