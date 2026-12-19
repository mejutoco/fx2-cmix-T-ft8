#!/usr/bin/env python3
"""Full enwik9 test in CPU-only clean rooms with a delegated cgroup v2 budget."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

from hutter_audit import (audit, sha, linux_x86_elf, ENWIK9_BYTES, ENWIK9_SHA256,
                         RAM_LIMIT, DISK_LIMIT)


def disk_bytes(folder):
    total = 0
    for p in folder.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            pass
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compressor", type=Path, required=True)
    parser.add_argument("--enwik9", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cgroup-parent", type=Path, required=True,
                        help="writable delegated cgroup v2 directory with memory controller")
    parser.add_argument("--geekbench5-single-core", type=float, required=True)
    parser.add_argument("--option-bytes", type=int, default=2)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("final validation requires native Linux x86-64; Mac results are development only")
    if not math.isfinite(args.geekbench5_single_core) or args.geekbench5_single_core <= 0:
        parser.error("supply the test CPU's measured Geekbench5 single-core score")
    if args.option_bytes < 0:
        parser.error("option bytes cannot be negative")
    for tool in ["bwrap", "taskset"]:
        if not shutil.which(tool):
            parser.error("validation host needs " + tool + " (validator dependency, not decoder dependency)")
    comp, source = args.compressor.resolve(), args.enwik9.resolve()
    if not linux_x86_elf(comp):
        parser.error("compressor is not a Linux x86 ELF executable")
    if source.stat().st_size != ENWIK9_BYTES or sha(source) != ENWIK9_SHA256:
        parser.error("input is not canonical full enwik9")
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    fs = os.statvfs(out)
    capacity = fs.f_blocks * fs.f_frsize
    if capacity > DISK_LIMIT:
        parser.error("output must be on a dedicated filesystem of at most 100,000,000,000 bytes; "
                     "this enforces the temporary-disk limit rather than merely sampling it")
    evidence = {"platform": "linux-x86_64", "machine": platform.platform(),
        "compressor_sha256": sha(comp), "geekbench5_single_core": args.geekbench5_single_core,
        "memory_limit_bytes": RAM_LIMIT, "single_cpu_affinity": True,
        "temporary_filesystem_capacity_bytes": capacity,
        "sandbox": "bubblewrap-unshare-all-private-dev", "decoder_only_input": "archive9"}
    cpu = min(os.sched_getaffinity(0))
    evidence["pinned_cpu"] = cpu
    evidence["host_memory_info"] = next(
        (line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:")), "unknown")
    evidence["processor"] = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), "unknown")

    def run(name, folder, bindings, program):
        group = args.cgroup_parent.resolve() / ("fx2-" + str(os.getpid()) + "-" + name)
        group.mkdir()
        try:
            (group / "memory.max").write_text(str(RAM_LIMIT))
            (group / "memory.swap.max").write_text("0")
            if not (group / "memory.peak").exists():
                raise RuntimeError("kernel must expose cgroup memory.peak")
            command = ["taskset", "-c", str(cpu), "bwrap", "--unshare-all", "--die-with-parent",
                       "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                       "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                       "--setenv", "LC_ALL", "C", "--setenv", "OMP_NUM_THREADS", "1"]
            for p in ["/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache"]:
                if Path(p).exists(): command += ["--ro-bind", p, p]
            command += ["--bind", str(folder), "/work"]
            for host, guest in bindings:
                command += ["--ro-bind", str(host), guest]
            command += ["--chdir", "/work"] + program
            (out / (name + "-command.json")).write_text(json.dumps(command, indent=2) + "\n")

            def enter_group():
                (group / "cgroup.procs").write_text(str(os.getpid()))

            start = time.monotonic(); peak_disk = 0
            deadline = 70000 / args.geekbench5_single_core * 3600
            with (out / (name + ".log")).open("w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           preexec_fn=enter_group, start_new_session=True)
                failure = None
                while process.poll() is None:
                    peak_disk = max(peak_disk, disk_bytes(out))
                    if peak_disk > DISK_LIMIT or time.monotonic() - start >= deadline:
                        failure = "disk or wall-time budget exceeded"
                        (group / "cgroup.kill").write_text("1")
                        break
                    time.sleep(0.2)
                code = process.wait()
            elapsed = time.monotonic() - start
            peak_disk = max(peak_disk, disk_bytes(out))
            events = dict(line.split() for line in (group / "memory.events").read_text().splitlines())
            result = {"exit_code": code, "wall_seconds": elapsed,
                "memory_peak_bytes": int((group / "memory.peak").read_text()),
                "disk_peak_bytes": peak_disk, "memory_max_events": int(events.get("max", "0")),
                "memory_oom_kill_events": int(events.get("oom_kill", "0")),
                "cpu_stat": (group / "cpu.stat").read_text(), "failure": failure}
            evidence[name] = result
            (out / "resource-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            if code != 0 or failure:
                raise RuntimeError(name + " failed; see validator logs")
        finally:
            # Empty cgroups only; never remove host cgroup data recursively.
            group.rmdir()

    encode = out / "encode"; decode = out / "decode"
    encode.mkdir(); decode.mkdir()
    run("compress", encode, [(comp, "/work/cmix"), (source, "/work/enwik9")],
        ["./cmix", "-e", "enwik9", "enwik9.comp"])
    archive = encode / "archive9"
    if not archive.exists() or not linux_x86_elf(archive):
        raise RuntimeError("compressor did not produce a Linux x86 archive9")
    evidence["archive_sha256"] = sha(archive)
    # The decoder gets only its own self-extracting archive. enwik9 and the
    # compressor's temporary directory are absent from its filesystem namespace.
    run("decompress", decode, [(archive, "/work/archive9")], ["./archive9"])
    evidence_path = out / "resource-evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    result = audit(comp, archive, decode / "enwik9_uncompressed", evidence, args.option_bytes)
    (out / "technical-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["technical_checks_pass"] else 1)


if __name__ == "__main__":
    main()
