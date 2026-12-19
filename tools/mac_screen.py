#!/usr/bin/env python3
"""Screen causal heads on framed slices of the authentic preprocessing stream."""
import argparse
import array
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import re

from hutter_audit import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    stream_dir = args.stream_dir.resolve()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    status = {"pid": os.getpid(), "phase": "waiting for preprocessing",
              "hutter_improvement_proven": False, "component_results": []}

    def save():
        stage = out / "status.json.tmp"
        stage.write_text(json.dumps(status, indent=2) + "\n")
        stage.replace(out / "status.json")

    save()
    deadline = time.monotonic() + 1800
    while not (stream_dir / "manifest.json").exists():
        failure = stream_dir / "failure.json"
        if failure.exists() or time.monotonic() > deadline:
            reason = failure.read_text() if failure.exists() else "preprocessing timeout (30 minutes)"
            status.update(phase="failed preparation", failure=reason); save()
            raise RuntimeError(reason)
        time.sleep(2)
    manifest = json.loads((stream_dir / "manifest.json").read_text())
    tokens = stream_dir / "ppmd-bytes.uint8"
    if sha(tokens) != manifest["tokens_sha256"]:
        raise RuntimeError("exported token stream fingerprint differs")
    boundaries = array.array("i")
    with (stream_dir / "article-boundaries.int32").open("rb") as stream:
        boundaries.fromfile(stream, (stream_dir / "article-boundaries.int32").stat().st_size // 4)
    if sys.byteorder != "little": boundaries.byteswap()
    offsets = [0, boundaries[len(boundaries) // 2]]
    status["stream_manifest"] = manifest
    try:
        for index, offset in enumerate(offsets):
            status.update(phase="component slice " + str(index), offset=offset); save()
            target = out / ("slice-" + str(index))
            command = [sys.executable, str(root / "tools/mac_roundtrip_probe.py"),
                "--output", str(target), "--token-stream", str(tokens), "--offset", str(offset),
                "--length", "65536", "--variants", "baseline", "online", "gated"]
            with (out / ("slice-" + str(index) + ".log")).open("w") as log:
                child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
                status["child_pid"] = child.pid; save()
                code = child.wait()
            if code: raise RuntimeError("component probe failed; see its log")
            report = json.loads((target / "results.json").read_text())
            baseline = report["results"][0]["archive_bytes"]
            result = {"slice_offset": offset, "slice_tokens": 65536,
                      "scope": report["purpose"], "variants": []}
            for r in report["results"]:
                loss = re.findall(r"transformer loss: ([0-9.]+) nats/token over ([0-9]+)",
                    (target / r["variant"] / "encode.log").read_text())[-1]
                result["variants"].append({"variant": r["variant"],
                    "ppmd_transport_archive_bytes": r["archive_bytes"], "roundtrip_verified": r["roundtrip_verified"],
                    "transformer_loss_nats_per_token": float(loss[0]),
                    "encode_seconds": r["encode"]["wall_seconds"], "decode_seconds": r["decode"]["wall_seconds"],
                    "probability_trace_sha256": r["probability_trace_sha256"]})
            status["component_results"].append(result); save()
        status.update(phase="complete", note="Component slices are not full CMIX or qualifying enwik9 scores.")
    except Exception as error:
        status.update(phase="failed", failure=str(error)); raise
    finally:
        status.pop("child_pid", None); save()


if __name__ == "__main__":
    main()
