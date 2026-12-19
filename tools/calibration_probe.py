#!/usr/bin/env python3
"""Offline diagnostic calibration on traced probabilities; not a Hutter score."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    results = {"purpose": "diagnostic probability calibration; no full CMIX or submission-size claim",
               "hutter_improvement_proven": False, "slices": []}
    for sample in sorted(args.screen.resolve().glob("slice-*/results.json")):
        folder = sample.parent
        fixture = folder / "fixture"
        raw = fixture.read_bytes()
        target = np.frombuffer(b"\0" + len(raw).to_bytes(4, "big") + raw, dtype=np.uint8).astype(int)
        ppmd_path = out / (folder.name + "-ppmd.f16")
        command = [str(root / ".local/bin/cmix-mac-baseline"), "--ppmd-only",
                   "--save-ppmd-probs", str(ppmd_path), "-n", str(fixture), str(out / (folder.name + ".ppmd"))]
        with (out / (folder.name + "-ppmd.log")).open("w") as log:
            subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        def rows(path):
            data = np.fromfile(path, dtype="<f2").reshape(-1, 205).astype(np.float64)
            if len(data) != len(target): raise ValueError("trace length differs from targets")
            # Preserve the baseline's documented HalfToFloat quirk: F16C
            # widens the first 200 entries exactly; the scalar last five
            # entries decode subnormal halves at half their IEEE value.
            tail = data[:, 200:]
            tail[(tail > 0) & (tail < 2 ** -14)] *= 0.5
            # Traces are emitted after observing each byte, predicting its successor.
            data = np.vstack([np.ones((1, 205)), data[:-1]])
            data = np.maximum(data, np.float64(np.float32(1e-6)))
            return data / data.sum(axis=1, keepdims=True)
        q, p = rows(folder / "baseline/encode-probs"), rows(ppmd_path)
        nll = -np.log(q[np.arange(len(target)), target]).mean()
        logged = float(re.findall(r"transformer loss: ([0-9.]+)",
                                  (folder / "baseline/encode.log").read_text())[-1])
        if abs(nll - logged) > 1e-6:
            raise ValueError(f"trace/target alignment failed: {nll} vs {logged}")
        # Calibration settings may be screened on slice 0; comparison on the
        # second slice must report that fixed choice, not a per-slice oracle.
        burnin = 4096
        logq, logp = np.log(q[burnin:]), np.log(p[burnin:])
        y = target[burnin:]
        candidates = []
        for scale in [0.90, 0.95, 0.98, 1.0, 1.02, 1.05, 1.10]:
            for prior in [-0.10, -0.05, 0.0, 0.025, 0.05, 0.10, 0.15]:
                logits = scale * logq + prior * logp
                maximum = logits.max(axis=1)
                lse = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
                loss = float((lse - logits[np.arange(len(y)), y]).mean())
                candidates.append({"logit_scale": scale, "prior_power": prior,
                                   "loss_nats_per_token": loss})
        baseline = next(r["loss_nats_per_token"] for r in candidates if r["logit_scale"] == 1 and r["prior_power"] == 0)
        results["slices"].append({"name": folder.name, "burnin_tokens": burnin,
            "trace_alignment_checked": True, "baseline_loss": baseline,
            "candidates": sorted(candidates, key=lambda x:x["loss_nats_per_token"])})
        args.output.joinpath("results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(folder.name, "baseline", baseline, "best diagnostic",results["slices"][-1]["candidates"][0], flush=True)
    if len(results["slices"]) >= 2:
        choice = results["slices"][0]["candidates"][0]
        confirmations = []
        for s in results["slices"][1:]:
            c = next(x for x in s["candidates"] if x["logit_scale"] == choice["logit_scale"] and x["prior_power"] == choice["prior_power"])
            confirmations.append({"slice": s["name"], "fixed_choice": c,
                "relative_loss_change_percent": 100 * (c["loss_nats_per_token"] / s["baseline_loss"] - 1)})
        results["choice_from_first_slice"] = choice
        results["confirmation_slices"] = confirmations
        (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
