#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
case "$(uname -m)" in arm64|aarch64) ;; *) echo "Apple Silicon development only" >&2; exit 1;; esac
variant=${1:-baseline}
case "$variant" in
  baseline) defines='-DSEED=923 -DUPDATE_LIMIT=3000' ;;
  online) defines='-DSEED=923 -DUPDATE_LIMIT=3000 -DFX2T_ONLINE_ADAPTER' ;;
  gated) defines='-DSEED=923 -DUPDATE_LIMIT=3000 -DFX2T_ONLINE_ADAPTER -DFX2T_SAFE_MIX' ;;
  *) echo "usage: $0 baseline|online|gated" >&2; exit 2 ;;
esac
if [ ! -d .local/simde/simde ]; then
  mkdir -p .local
  git clone --depth 1 --branch v0.8.2 https://github.com/simd-everywhere/simde.git .local/simde
fi
actual=$(git -C .local/simde rev-parse HEAD)
if [ "$actual" != 71fd833d9666141edcd1d3c109a80e228303d8d7 ]; then
  echo "SIMDe revision mismatch" >&2; exit 1
fi
common="-std=c++17 -DFX2T_ARM_DEVELOPMENT -Itools/arm_compat -I.local/simde -fno-exceptions -fno-threadsafe-statics -Wno-unknown-escape-sequence -Wno-unneeded-internal-declaration -Wno-unused-variable -Wno-format -Wno-deprecated-declarations"
make clean
make -j1 cmix CC=clang++ \
  "CPPFLAGS_PART-THAT-SHOULD-BE-FAST=$common $defines -O3 -ffp-model=fast" \
  "CPPFLAGS_PART-THAT-CAN-BE-SLOW=$common $defines -Os" \
  "CPPFLAGS_TRANSFORMER=$common -O3 -fno-math-errno" \
  'LFLAGS=-std=c++17 -Wl,-dead_strip'
mkdir -p .local/bin
cp cmix ".local/bin/cmix-mac-$variant"
echo "Development build only: .local/bin/cmix-mac-$variant"
