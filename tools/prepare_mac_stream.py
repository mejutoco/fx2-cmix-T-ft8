#!/usr/bin/env python3
"""Export the exact enwik9 preprocessing stream without a 300GB prior dump.

Development-only asset storage avoids model-based dictionary compression. It
recovers the identical dictionary/order/weights before using the original -e
preprocessing path; its Mach-O executable sizes are never submission results.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from hutter_audit import ENWIK9_BYTES, ENWIK9_SHA256, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    source = root / "data/enwik9"
    if source.stat().st_size != ENWIK9_BYTES or sha(source) != ENWIK9_SHA256:
        raise ValueError("canonical enwik9 required")
    binary = root / ".local/bin/cmix-mac-baseline"

    def run(command, name):
        with (out / (name + ".log")).open("w") as log:
            result = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            (out / "failure.json").write_text(json.dumps({"stage": name,
                "exit_code": result.returncode, "log": name + ".log"}, indent=2) + "\n")
            raise RuntimeError(name + " failed; see its log")

    dictionary, order = out / "stored-dictionary", out / "stored-order"
    run([str(binary), "-s", str(root / "dictionary/english.dic"), str(dictionary)], "dictionary")
    run([str(binary), "-s", str(root / "src/readalike_prepr/data/new_article_order"), str(order)], "order")
    weights = root / "models/6m-q4-fp32.tfwc2"
    run([str(binary), "-h", str(dictionary.stat().st_size), str(order.stat().st_size),
         "0", str(weights.stat().st_size)], "header")
    packaged = out / "cmix"
    with packaged.open("wb") as target:
        for path in [binary, dictionary, order, weights, out / "header.dat"]:
            with path.open("rb") as stream: shutil.copyfileobj(stream, target)
    packaged.chmod(0o755)
    tokens, boundaries = out / "ppmd-bytes.uint8", out / "article-boundaries.int32"
    run([str(packaged), "-e", str(source), str(out / "unused.comp"), "--bytes-only",
         "--save-ppmd-bytes", str(tokens), "--save-article-boundaries", str(boundaries)], "preprocess")
    # Read from the hash-verified published ft8 archive's coding header:
    # 586459020 preprocessed bytes and exactly 205 vocabulary entries.
    if tokens.stat().st_size != 586459020:
        (out / "failure.json").write_text(json.dumps({"stage": "length check",
            "expected_bytes": 586459020, "actual_bytes": tokens.stat().st_size}) + "\n")
        raise ValueError("native preprocessing length differs from published ft8 archive")
    seen = set()
    with tokens.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            seen.update(data)
    if seen != set(range(205)):
        (out / "failure.json").write_text(json.dumps({"stage": "vocabulary check",
            "expected_symbols": 205, "actual_symbols": len(seen)}) + "\n")
        raise ValueError("native preprocessing vocabulary differs from 205-symbol model")
    (out / "manifest.json").write_text(json.dumps({"input_bytes": ENWIK9_BYTES,
        "input_sha256": ENWIK9_SHA256, "tokens_bytes": tokens.stat().st_size,
        "published_ft8_length_and_vocabulary_checked": True,
        "tokens_sha256": sha(tokens), "boundaries_sha256": sha(boundaries),
        "purpose": "exact preprocessing/index export; no full archive or qualification score"}, indent=2) + "\n")
    print("Preprocessed stream verified and exported:", tokens, flush=True)


if __name__ == "__main__":
    main()
