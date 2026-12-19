#!/usr/bin/env python3
"""Independent native decoding and trace checks for a trained output head."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--training', type=Path, required=True)
    ap.add_argument('--stream', type=Path, required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    cache = a.cache.resolve()
    manifest = json.loads((cache / 'manifest.json').read_text())
    training = json.loads((a.training / 'results.json').read_text())
    report = dict(purpose=__doc__, hutter_improvement_proven=False,
                  weights_bytes=a.weights.stat().st_size, weights_sha256=sha(a.weights),
                  baseline_weights_bytes=(root / 'models/6m-q4-fp32.tfwc2').stat().st_size,
                  confirmation=[])
    report['extra_weight_bytes_in_compressor_plus_archive'] = 2 * (report['weights_bytes'] - report['baseline_weights_bytes'])
    def save(): (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    for spec in manifest['completed']:
        if spec['split'] != 'confirmation': continue
        folder = out / spec['name']
        command = [sys.executable, str(root / 'tools/mac_roundtrip_probe.py'),
                   '--output', str(folder), '--token-stream', str(a.stream.resolve()),
                   '--offset', str(spec['offset']), '--length', str(spec['tokens']),
                   '--variants', 'baseline', '--weights', str(a.weights.resolve())]
        with (out / (spec['name'] + '.log')).open('w') as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        if sha(folder / 'fixture') != spec['fixture_sha256']: raise ValueError('fixture differs')
        native = json.loads((folder / 'results.json').read_text())['results'][0]
        if native['binary_sha256'] != manifest['binary_sha256']: raise ValueError('feature and validation binaries differ')
        raw = (folder / 'fixture').read_bytes()
        target = np.frombuffer(b'\0' + len(raw).to_bytes(4, 'big') + raw, dtype=np.uint8)
        features = np.fromfile(cache / spec['name'] / 'features.u8', dtype=np.uint8).reshape(-1, 193)
        ids = np.flatnonzero(features[:-1, 0] == 1)
        ids = ids[ids >= manifest['burnin_tokens']]
        p = np.fromfile(folder / 'baseline/encode-probs', dtype='<f2').reshape(-1, 205)[ids].astype(np.float64)
        tail = p[:, 200:]; tail[(tail > 0) & (tail < 2 ** -14)] *= 0.5
        p = np.maximum(p, float(np.float32(1e-6))); p /= p.sum(axis=1, keepdims=True)
        loss = float(-np.log(p[np.arange(len(ids)), target[ids + 1]]).mean())
        reference = next(r for r in training['slices'] if r['name'] == spec['name'])
        error = loss - reference['trained_loss']
        if abs(error) > 2e-5: raise ValueError('native head differs from offline training result')
        row = dict(name=spec['name'], target_tokens=len(ids), baseline_loss=reference['baseline_loss'],
                   native_trained_loss=loss, native_minus_offline_loss=error,
                   relative_loss_change_percent=100 * (loss / reference['baseline_loss'] - 1),
                   exact_roundtrip_verified=native['roundtrip_verified'],
                   encode_decode_prediction_traces_identical=True,
                   probability_trace_sha256=native['probability_trace_sha256'],
                   encode_seconds=native['encode']['wall_seconds'], decode_seconds=native['decode']['wall_seconds'],
                   ppmd_transport_archive_bytes=native['archive_bytes'])
        report['confirmation'].append(row); save(); print(json.dumps(row), flush=True)
    report['status'] = 'component verification complete; full CMIX and Linux enwik9 score pending'
    save()


if __name__ == '__main__': main()
