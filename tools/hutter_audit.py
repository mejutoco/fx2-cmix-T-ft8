"""Artifact accounting and fail-closed technical checks; never an award claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

OFFICIAL_BASELINE = 100424672
REPOSITORY_BASELINE = 100367271
ENWIK9_BYTES = 1000000000
ENWIK9_SHA256 = "159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc"
RAM_LIMIT = 10000000000
DISK_LIMIT = 100000000000


def strict_one_percent_target(baseline):
    # Integer arithmetic: S must be strictly less than 0.99 * baseline.
    return (99 * baseline - 1) // 100


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def linux_x86_elf(path):
    with Path(path).open("rb") as stream:
        data = stream.read(20)
    return (len(data) >= 20 and data[:4] == b"\x7fELF" and data[5] == 1 and
            ((data[4] == 2 and struct.unpack_from("<H", data, 18)[0] == 62) or
             (data[4] == 1 and struct.unpack_from("<H", data, 18)[0] == 3)))


def audit(compressor, archive, decoded, evidence, option_bytes=0):
    compressor, archive, decoded = map(Path, [compressor, archive, decoded])
    if option_bytes < 0:
        raise ValueError("option bytes cannot be negative")
    total = compressor.stat().st_size + archive.stat().st_size + option_bytes
    target = min(strict_one_percent_target(OFFICIAL_BASELINE),
                 strict_one_percent_target(REPOSITORY_BASELINE))
    checks = {
        "compressor_is_linux_x86": linux_x86_elf(compressor),
        "archive_is_linux_x86": linux_x86_elf(archive),
        "strictly_more_than_one_percent_better_than_both_baselines": total <= target,
        "full_enwik9_size": decoded.stat().st_size == ENWIK9_BYTES,
        "full_enwik9_sha256": sha(decoded) == ENWIK9_SHA256,
        "measured_on_linux_x86": evidence.get("platform") == "linux-x86_64",
        "isolated_no_network_no_gpu": evidence.get("sandbox") == "bubblewrap-unshare-all-private-dev",
        "cgroup_memory_enforced": evidence.get("memory_limit_bytes") == RAM_LIMIT,
        "single_cpu_affinity_enforced": evidence.get("single_cpu_affinity") is True,
        "bounded_temporary_filesystem": (isinstance(evidence.get("temporary_filesystem_capacity_bytes"), int)
            and 0 < evidence["temporary_filesystem_capacity_bytes"] <= DISK_LIMIT),
        "decoded_without_input_or_external_model": evidence.get("decoder_only_input") == "archive9",
        "compressor_fingerprint_matches_test": evidence.get("compressor_sha256") == sha(compressor),
        "archive_fingerprint_matches_test": evidence.get("archive_sha256") == sha(archive),
    }
    score = evidence.get("geekbench5_single_core")
    valid_score = isinstance(score, (int, float)) and math.isfinite(score) and score > 0
    checks["geekbench5_score_supplied"] = valid_score
    for name in ["compress", "decompress"]:
        run = evidence.get(name, {})
        checks[name + "_exit_zero"] = run.get("exit_code") == 0
        checks[name + "_ram_within_limit"] = (isinstance(run.get("memory_peak_bytes"), int) and
                                             0 < run["memory_peak_bytes"] <= RAM_LIMIT)
        checks[name + "_disk_within_limit"] = (isinstance(run.get("disk_peak_bytes"), int) and
                                              0 <= run["disk_peak_bytes"] <= DISK_LIMIT)
        checks[name + "_within_time_limit"] = (valid_score and
            isinstance(run.get("wall_seconds"), (int, float)) and
            0 < run["wall_seconds"] < 70000 / score * 3600)
        checks[name + "_no_oom_kill"] = run.get("memory_oom_kill_events") == 0
    return {"technical_checks_pass": all(checks.values()), "checks": checks,
            "compressor_bytes": compressor.stat().st_size, "archive_bytes": archive.stat().st_size,
            "charged_option_bytes": option_bytes, "total_submission_bytes": total,
            "official_baseline_bytes": OFFICIAL_BASELINE, "repository_baseline_bytes": REPOSITORY_BASELINE,
            "strict_target_bytes": target, "bytes_above_target": total - target,
            "eligibility": "Unconfirmed. Requires current-rule review, public source/artifacts, "
                           "authorship agreement and independent verification by the prize committee."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["compressor", "archive", "decoded", "evidence", "output"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--option-bytes", type=int, default=2)
    a = parser.parse_args()
    result = audit(a.compressor, a.archive, a.decoded,
                   json.loads(a.evidence.read_text()), a.option_bytes)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["technical_checks_pass"] else 1)
