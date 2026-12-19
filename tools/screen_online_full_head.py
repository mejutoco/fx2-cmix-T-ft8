#!/usr/bin/env python3
"""Approximate causal full-output adaptation on cached backbone rows.

This screening tool never exports a runtime model or claims a codec score.
Updates occur only after each complete 32-target batch has been predicted.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pysrc.tensor_format import read_tensor_file
from tools.train_output_head import bf16, rounded_probs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--learning-rates', nargs='+', type=float, default=[0.0001, 0.0003, 0.001])
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(923)
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.cache / 'manifest.json').read_text())
    scale = float(bf16(read_tensor_file(a.reference)['unembedding.quantize_activation.scale'][1])[0])
    report = dict(purpose=__doc__, hutter_improvement_proven=False, runtime_implemented=False, results=[])
    started = time.monotonic()
    for lr in a.learning_rates:
        for spec in manifest['completed']:
            if spec['split'] != 'confirmation': continue
            folder = a.cache / spec['name']
            raw = (folder / 'fixture').read_bytes()
            target = np.frombuffer(b'\0' + len(raw).to_bytes(4, 'big') + raw, dtype=np.uint8)
            features = np.fromfile(folder / 'features.u8', dtype=np.uint8).reshape(-1, 193)
            ids = np.flatnonzero(features[:-1, 0] == 1)
            x = torch.from_numpy((features[ids, 1:].astype(np.float32) - 128) * scale)
            y = torch.from_numpy(target[ids + 1].astype(np.int64))
            base = np.fromfile(folder / 'probs.f16', dtype='<f2').reshape(-1, 205)[ids].astype(np.float32)
            # Requantize after adaptation. Starting from the cached IEEE-half
            # values approximates original unrounded probabilities; native
            # verification is mandatory if this diagnostic looks promising.
            log_base = torch.from_numpy(np.log(np.maximum(base, 1e-30)))
            scored = ids >= manifest['burnin_tokens']
            baseline = rounded_probs(base)
            baseline_loss = float(-np.log(baseline[np.arange(len(ids)), y.numpy()])[scored].mean())
            head = torch.nn.Linear(192, 205)
            torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
            optimizer = torch.optim.Adam(head.parameters(), lr=lr, betas=(0.0, 0.9999), eps=1e-8)
            total = 0.0; count = 0
            for start in range(0, len(ids), 32):
                stop = min(len(ids), start + 32)
                logits = log_base[start:stop] + head(x[start:stop])
                p = rounded_probs(torch.softmax(logits.detach(), -1).numpy())
                mask = scored[start:stop]
                total += float(-np.log(p[np.arange(stop-start), y[start:stop].numpy()])[mask].sum())
                count += int(mask.sum())
                # No weight update until every prediction in this batch has
                # been evaluated against its subsequently observed target.
                if stop - start == 32:
                    loss = torch.nn.functional.cross_entropy(logits, y[start:stop])
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 0.25)
                    optimizer.step()
            row = dict(learning_rate=lr, slice=spec['name'], targets=count,
                       baseline_loss=baseline_loss, approximate_online_loss=total/count,
                       relative_loss_change_percent=100 * (total/count/baseline_loss - 1),
                       elapsed_seconds=time.monotonic() - started)
            report['results'].append(row)
            (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(row), flush=True)


if __name__ == '__main__': main()
