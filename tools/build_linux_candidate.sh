#!/bin/bash
set -euo pipefail
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo 'Native Linux x86-64 required for submission builds.' >&2; exit 1;
}
variant=${1:-baseline}
case "$variant" in
  baseline) extra='' ;;
  online) extra='-DFX2T_ONLINE_ADAPTER' ;;
  gated) extra='-DFX2T_ONLINE_ADAPTER -DFX2T_SAFE_MIX' ;;
  *) echo "usage: $0 baseline|online|gated [experimental-weights.tfwc2]" >&2; exit 2 ;;
esac
for tool in clang++-17 llvm-profdata-17 make objdump upx-ucl python3; do
  command -v "$tool" >/dev/null || { echo "Missing build tool: $tool" >&2; exit 1; }
done
weights=$(realpath "${2:-models/6m-q4-fp32.tfwc2}")
[[ $# -le 2 && -f "$weights" ]] || { echo 'Invalid weights or arguments' >&2; exit 2; }
destination="candidates/$variant"
if [[ $# -eq 2 ]]; then
  digest=$(sha256sum "$weights")
  destination="$destination-${digest:0:12}"
fi
[[ ! -e "$destination" ]] || { echo "Refusing to overwrite $destination" >&2; exit 1; }
TF_WEIGHTS="$weights" EXTRA_DEFINES="$extra" bash ./build_and_construct_comp.sh
mkdir -p "$destination"
cp run/cmix "$destination/cmix"
python3 - "$variant" "$extra" "$destination" "$weights" <<'PY'
import hashlib,json,sys,subprocess
from pathlib import Path
variant,flags,folder,weights=sys.argv[1:]
root=Path.cwd();folder=Path(folder)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[]
for name in ['src','cpp_infer/src']:
    files += [p for p in Path(name).rglob('*') if p.suffix in ['.h','.cpp']]
files += [Path(p) for p in ['makefile','build_and_construct_comp.sh',
    'tools/build_linux_candidate.sh','models/6m-q4-fp32.tfwc2',
    'dictionary/english.dic','src/readalike_prepr/data/new_article_order']]
report={'variant':variant,'extra_defines':flags,'compressor_bytes':(folder/'cmix').stat().st_size,
    'embedded_weights_sha256':sha(Path(weights)), 'embedded_weights_bytes':Path(weights).stat().st_size,
    'compressor_sha256':sha(folder/'cmix'),'source_sha256':{str(p):sha(p) for p in files},
    'git_base':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    'compiler':subprocess.check_output(['clang++-17','--version'],text=True),
    'compression_result':'unmeasured; build success is not a qualifying score'}
(folder/'build-manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))
PY
