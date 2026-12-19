#!/usr/bin/env python3
"""Full CMIX ensemble on a small framed fixture, with a Mac development RSS cap.

Archive differences here use the transformer in the real mixers. This remains
a fresh-context component experiment, never a full enwik9 or qualifying score.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import signal
import subprocess
import time


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--candidate-binary', type=Path, help='optional online/gated development executable')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--rss-limit-bytes', type=int, default=4000000000)
    ap.add_argument('--run-timeout-seconds', type=int, default=180)
    a = ap.parse_args()
    if platform.system() != 'Darwin': ap.error('Mac development probe only; use validate_linux.py on Linux')
    if a.rss_limit_bytes <= 0 or a.run_timeout_seconds <= 0: ap.error('positive development limits required')
    root = Path(__file__).resolve().parents[1]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    fixture = out / 'fixture'; shutil.copy2(a.fixture.resolve(), fixture)
    binary = out / 'cmix'; shutil.copy2(root / '.local/bin/cmix-mac-baseline', binary)
    candidate_binary = binary
    if a.candidate_binary:
        candidate_binary = out / 'cmix-candidate'
        shutil.copy2(a.candidate_binary.resolve(), candidate_binary)
    report = dict(purpose=__doc__, hutter_improvement_proven=False,
                  fixture_bytes=fixture.stat().st_size, fixture_sha256=sha(fixture),
                  development_rss_limit_bytes=a.rss_limit_bytes, run_timeout_seconds=a.run_timeout_seconds,
                  binary_sha256=sha(binary), results=[], status='running')
    def save(): (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    def run(command, log):
        start = time.monotonic(); peak = 0; failure = None
        with log.open('w') as f:
            p = subprocess.Popen(command, cwd=log.parent, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                pid, status, usage = os.wait4(p.pid, os.WNOHANG)
                if pid: p.returncode = os.waitstatus_to_exitcode(status); break
                r = subprocess.run(['ps', '-o', 'rss=', '-p', str(p.pid)], capture_output=True, text=True)
                if r.stdout.strip(): peak = max(peak, int(r.stdout.strip()) * 1024)
                if peak > a.rss_limit_bytes or time.monotonic() - start > a.run_timeout_seconds:
                    failure = 'development RSS/time cap exceeded'
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    _, status, usage = os.wait4(p.pid, 0)
                    p.returncode = os.waitstatus_to_exitcode(status); break
                time.sleep(0.25)
        r = dict(exit_code=p.returncode, wall_seconds=time.monotonic() - start,
                 peak_rss_bytes=usage.ru_maxrss, sampled_peak_rss_bytes=peak, failure=failure)
        if p.returncode or failure:
            report.update(status='stopped development probe', failed_run=r, log=str(log)); save()
            raise RuntimeError('fullmix development probe stopped; see results and log')
        return r
    try:
        for name, weights in [('baseline', root / 'models/6m-q4-fp32.tfwc2'), ('candidate', a.weights.resolve())]:
            folder = out / name; folder.mkdir()
            fingerprint = sha(weights)
            codec = binary if name == 'baseline' else candidate_binary
            common = [str(codec), '--transformer', str(weights)]
            encode = run(common + ['--save-transformer-probs', str(folder / 'encode-probs'),
                         '-n', str(fixture), str(folder / 'archive')], folder / 'encode.log')
            decode = run(common + ['--save-transformer-probs', str(folder / 'decode-probs'),
                         '-d', str(folder / 'archive'), str(folder / 'decoded')], folder / 'decode.log')
            if sha(folder / 'decoded') != sha(fixture): raise ValueError('fullmix decode differs')
            if sha(folder / 'encode-probs') != sha(folder / 'decode-probs'): raise ValueError('fullmix probability traces differ')
            if sha(weights) != fingerprint: raise ValueError('weights changed')
            record = dict(name=name, weights_sha256=fingerprint, weights_bytes=weights.stat().st_size,
                          binary_sha256=sha(codec),
                          archive_bytes=(folder / 'archive').stat().st_size,
                          exact_roundtrip_verified=True, encode_decode_prediction_traces_identical=True,
                          encode=encode, decode=decode)
            report['results'].append(record); save(); print(json.dumps(record), flush=True)
        base, candidate = report['results']
        report.update(status='complete', archive_byte_change=candidate['archive_bytes'] - base['archive_bytes'],
                      relative_archive_change_percent=100 * (candidate['archive_bytes'] / base['archive_bytes'] - 1),
                      extra_weights_in_two_artifacts=2 * (candidate['weights_bytes'] - base['weights_bytes']))
        save()
    except BaseException:
        if report['status'] == 'running': report['status'] = 'failed'; save()
        raise


if __name__ == '__main__': main()
