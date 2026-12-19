#!/usr/bin/env python3
"""QAT of only the 39,360 output weights on cached, fixed backbone features.

Training may use MPS; the exported artifact uses the standalone CPU decoder.
Confirmation slices never select an epoch or update a parameter. Reported
component losses are not CMIX archive sizes or evidence of prize improvement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import platform

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pysrc.tensor_format import read_tensor_file, write_tensor_file


def bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rounded_probs(p):
    p = p.astype(np.float16).astype(np.float64)
    tail = p[:, 200:]
    tail[(tail > 0) & (tail < 2 ** -14)] *= 0.5
    p = np.maximum(p, float(np.float32(1e-6)))
    return p / p.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=1024)
    ap.add_argument('--learning-rate', type=float, default=0.04)
    ap.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    a = ap.parse_args()
    if a.epochs < 1 or a.batch_size < 1: ap.error('positive epochs and batch size required')
    torch.set_num_threads(2)
    torch.manual_seed(923)
    rng = np.random.default_rng(923)
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.cache / 'manifest.json').read_text())
    if len(manifest['completed']) != len(manifest['planned_slices']): raise ValueError('incomplete cache')
    tensors = read_tensor_file(a.reference)
    q4 = tensors['unembedding.weight.q'][1].copy()
    old_scale = bf16(tensors['unembedding.weight.scale'][1])
    new_scale = old_scale / np.float32(8)
    new_scale_bits = (new_scale.view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(bf16(new_scale_bits), new_scale)
    expanded = (q4.astype(np.int16) * 8).astype(np.int8)
    assert np.array_equal(q4 * old_scale[:, None], expanded * new_scale[:, None])
    activation_scale = bf16(tensors['unembedding.quantize_activation.scale'][1])[0]
    folded = new_scale * activation_scale
    device = torch.device(a.device)
    scale = torch.from_numpy(folded).to(device)
    weight = torch.nn.Parameter(torch.from_numpy(expanded.astype(np.float32)).to(device))
    result = dict(purpose=__doc__, hutter_improvement_proven=False,
                  torch_version=torch.__version__, numpy_version=np.__version__, platform=platform.platform(),
                  cache_manifest_sha256=sha(a.cache / 'manifest.json'),
                  reference_sha256=sha(a.reference), options=vars(a).copy(),
                  trainable_parameters=205 * 192, runtime_max_abs_weight=63,
                  scale_policy='fixed BF16 original scale divided by 8; original activation quantizer',
                  epochs=[], slices=[])
    result['options'] = {k: str(v) if isinstance(v, Path) else v for k, v in result['options'].items()}
    def save(): (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    def export(q, name):
        entries = []
        for key, (code, array) in tensors.items():
            if key == 'unembedding.weight.q': array = q
            if key == 'unembedding.weight.scale': array = new_scale_bits
            entries.append((key, code, array))
        write_tensor_file(str(out / name), entries)
    export(expanded, 'equivalent-q7.bin')
    datasets = []
    for spec in manifest['completed']:
        folder = a.cache / spec['name']
        for file, key in [('fixture', 'fixture_sha256'), ('features.u8', 'features_sha256'), ('probs.f16', 'probs_sha256')]:
            if sha(folder / file) != spec[key]: raise ValueError('cache fingerprint differs')
        raw = (folder / 'fixture').read_bytes()
        target = np.frombuffer(b'\0' + len(raw).to_bytes(4, 'big') + raw, dtype=np.uint8)
        records = np.fromfile(folder / 'features.u8', dtype=np.uint8).reshape(-1, 193)
        if len(records) != len(target): raise ValueError('feature/target mismatch')
        indices = np.flatnonzero(records[:-1, 0] == 1)
        indices = indices[indices >= manifest['burnin_tokens']]
        x = records[indices, 1:].astype(np.float32) - 128
        y = target[indices + 1].astype(np.int64)
        p = np.fromfile(folder / 'probs.f16', dtype='<f2').reshape(-1, 205)[indices].astype(np.float64)
        tail = p[:, 200:]; tail[(tail > 0) & (tail < 2 ** -14)] *= 0.5
        p = np.maximum(p, float(np.float32(1e-6))); p /= p.sum(axis=1, keepdims=True)
        baseline = float(-np.log(p[np.arange(len(y)), y]).mean())
        datasets.append(dict(spec=spec, x=torch.from_numpy(x).to(device),
                             y=torch.from_numpy(y).to(device), baseline=baseline))
        del p, x, y, records
    def logits(x, q):
        z = (x @ q.T) * scale
        return 15 * torch.tanh(z / 15)
    @torch.no_grad()
    def evaluate(dataset, q):
        total = 0.0
        for start in range(0, len(dataset['y']), 4096):
            x = dataset['x'][start:start + 4096]
            y = dataset['y'][start:start + 4096].cpu().numpy()
            p = rounded_probs(torch.softmax(logits(x, q), dim=-1).cpu().numpy())
            total += float(-np.log(p[np.arange(len(y)), y]).sum())
        return total / len(dataset['y'])
    # Quantizer, target alignment and cached-feature equivalence are checked
    # BEFORE optimization. The native trace remains the numerical authority.
    for d in datasets:
        loss = evaluate(d, weight.detach())
        error = loss - d['baseline']
        if abs(error) > 2e-5: raise ValueError(f'initial head/trace alignment: {error}')
        result['slices'].append(dict(name=d['spec']['name'], split=d['spec']['split'],
            targets=len(d['y']), baseline_loss=d['baseline'], equivalent_q7_loss=loss,
            initial_trace_error=error))
    save()
    train = [d for d in datasets if d['spec']['split'] == 'train']
    tx = torch.cat([d['x'] for d in train]); ty = torch.cat([d['y'] for d in train])
    optimizer = torch.optim.Adam([weight], lr=a.learning_rate)
    started = time.monotonic()
    for epoch in range(a.epochs):
        order = torch.from_numpy(rng.permutation(len(ty))).to(device)
        total = 0.0
        for start in range(0, len(ty), a.batch_size):
            index = order[start:start + a.batch_size]
            w = weight.clamp(-63, 63)
            # Straight-through rounding; the forward pass always uses int7.
            q = w + (w.round() - w).detach()
            loss = F.cross_entropy(logits(tx[index], q), ty[index])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            with torch.no_grad(): weight.clamp_(-63, 63)
            total += float(loss.detach().cpu()) * len(index)
        row = dict(epoch=epoch + 1, training_loss=total / len(ty), elapsed_seconds=time.monotonic() - started)
        result['epochs'].append(row); save(); print(json.dumps(row), flush=True)
    # Fixed last-epoch selection. Confirmation data is evaluated only now.
    q = weight.detach().round().clamp(-63, 63)
    for d, r in zip(datasets, result['slices']):
        loss = evaluate(d, q)
        r.update(trained_loss=loss, relative_loss_change_percent=100 * (loss / r['baseline_loss'] - 1))
        print(json.dumps(r), flush=True)
    final = q.cpu().numpy().astype(np.int8)
    export(final, 'trained-q7.bin')
    result.update(training_wall_seconds=time.monotonic() - started,
                  changed_output_weights=int(np.count_nonzero(final != expanded)),
                  trained_weights_sha256=sha(out / 'trained-q7.bin'),
                  selection_policy='fixed final epoch; confirmation data never selects parameters')
    save()


if __name__ == '__main__': main()
