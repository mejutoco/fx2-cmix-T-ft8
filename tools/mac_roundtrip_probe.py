#!/usr/bin/env python3
"""Synthetic integrated codec probe; never a Hutter score or enwik9 surrogate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import re
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-stream", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--length", type=int, default=65536)
    parser.add_argument("--weights", type=Path, help="experimental weights; never overwrites the baseline")
    parser.add_argument("--variants", nargs="+", choices=["baseline", "online", "gated"], default=["baseline", "online"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    report = {"purpose": "synthetic integration and causal roundtrip test only",
              "hutter_improvement_proven": False,
              "archive_predictor": "PPMD transport; --transformer-only traces/scores the transformer but does not code with it",
              "results": []}
    alphabet = bytes(range(205))
    text = b"The decoder learns only from previously decoded bytes. Context and replay are deterministic.\n"
    payload = (alphabet + text * 200)[:16384]
    if args.token_stream:
        if args.offset < 0 or args.length < 16384:
            parser.error("component slices require nonnegative offset and at least 16384 tokens")
        with args.token_stream.open("rb") as stream:
            stream.seek(args.offset)
            tokens = stream.read(args.length)
        if len(tokens) != args.length or any(x >= 205 for x in tokens):
            raise ValueError("incomplete or invalid 205-symbol token slice")
        payload = alphabet + tokens
        # The -n block length is itself coded. Keep its low byte at zero so
        # an otherwise valid 205-symbol slice does not acquire symbol 205
        # solely from the development framing length.
        payload += bytes((-len(payload)) % 256)
        report.update(purpose="framed PPMD+transformer component slice; not the full CMIX ensemble or enwik9 score",
                      slice_offset=args.offset, slice_tokens=args.length,
                      slice_sha256=hashlib.sha256(tokens).hexdigest(),
                      framing="205-symbol alphabet prefix, zero padding to a 256-byte boundary, normal -n storage framing")
    source = out / "fixture"
    source.write_bytes(payload)
    report["input_sha256"] = hashlib.sha256(payload).hexdigest()

    def run(command, log, cwd):
        with log.open("w") as stream:
            start = time.monotonic()
            p = subprocess.Popen(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise RuntimeError(f"codec failed ({p.returncode}); see {log}")
        return {"wall_seconds": time.monotonic() - start, "peak_rss_bytes": usage.ru_maxrss,
                "command": command}

    for variant in args.variants:
        folder = out / variant; folder.mkdir()
        binary = root / ".local/bin" / ("cmix-mac-" + variant)
        deadline = time.monotonic() + 600
        while not binary.exists():
            if time.monotonic() > deadline: raise RuntimeError("development build not ready")
            time.sleep(1)
        copied_binary = folder / "cmix"
        shutil.copy2(binary, copied_binary)
        binary = copied_binary
        weights = args.weights.resolve() if args.weights else root / "models/6m-q4-fp32.tfwc2"
        weights_sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        common = [str(binary), "--transformer-only", "--transformer", str(weights)]
        encode = run(common + ["--save-transformer-probs", str(folder / "encode-probs"),
                     "-n", str(source), str(folder / "archive")], folder / "encode.log", folder)
        decode = run(common + ["--save-transformer-probs", str(folder / "decode-probs"),
                     "-d", str(folder / "archive"), str(folder / "decoded")], folder / "decode.log", folder)
        if (folder / "decoded").read_bytes() != payload:
            raise RuntimeError(variant + " integrated roundtrip differs")
        if (folder / "encode-probs").read_bytes() != (folder / "decode-probs").read_bytes():
            raise RuntimeError(variant + " integrated probability trace differs")
        if hashlib.sha256(weights.read_bytes()).hexdigest() != weights_sha256:
            raise RuntimeError("weights changed during experiment")
        losses = re.findall(r"transformer loss: ([0-9.]+) nats/token over ([0-9]+)",
                            (folder / "encode.log").read_text())
        if not losses: raise RuntimeError("missing measured transformer loss")
        result = {"variant": variant, "input_bytes": len(payload),
                  "archive_bytes": (folder / "archive").stat().st_size,
                  "roundtrip_verified": True, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                  "weights_sha256": weights_sha256,
                  "transformer_loss_nats_per_token": float(losses[-1][0]),
                  "predicted_tokens": int(losses[-1][1]),
                  "probability_trace_sha256": hashlib.sha256((folder / "encode-probs").read_bytes()).hexdigest(),
                  "encode": encode, "decode": decode}
        report["results"].append(result)
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    print("Synthetic integration checks complete; no enwik9 compression claim.", flush=True)


if __name__ == "__main__":
    main()
