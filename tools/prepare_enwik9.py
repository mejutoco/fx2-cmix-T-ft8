#!/usr/bin/env python3
"""Acquire canonical enwik9 without loading a gigabyte into Python memory."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

from hutter_audit import ENWIK9_BYTES, ENWIK9_SHA256, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    target = args.data / "enwik9"
    if target.exists():
        if target.stat().st_size == ENWIK9_BYTES and sha(target) == ENWIK9_SHA256:
            print("Canonical enwik9 already verified:", target)
            return
        raise RuntimeError("existing enwik9 differs; refusing to overwrite")
    archive = args.data / "enwik9.zip"
    if not archive.exists():
        staged = archive.with_suffix(".zip.part")
        request = urllib.request.Request("https://mattmahoney.net/dc/enwik9.zip",
                                         headers={"User-Agent": "fx2-cmix-reproducible-benchmark"})
        with urllib.request.urlopen(request, timeout=60) as source, staged.open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        staged.replace(archive)
    staged = target.with_suffix(".part")
    h = hashlib.sha256(); length = 0
    with zipfile.ZipFile(archive) as z, z.open("enwik9") as source, staged.open("wb") as out:
        while True:
            data = source.read(1024 * 1024)
            if not data: break
            h.update(data); length += len(data); out.write(data)
    if length != ENWIK9_BYTES or h.hexdigest() != ENWIK9_SHA256:
        raise RuntimeError("download is not canonical enwik9; .part retained for inspection")
    staged.replace(target)
    print("Verified:", length, "bytes, SHA-256", h.hexdigest())


if __name__ == "__main__":
    main()
