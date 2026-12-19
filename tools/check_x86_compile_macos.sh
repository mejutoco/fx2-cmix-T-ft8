#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
test "$(uname -s)" = Darwin
# This checks the actual x86 intrinsic/assembly code paths with the optional
# head. It produces Mach-O, not Linux ELF, and never claims runtime validation.
make clean
make -j1 cmix CC=clang++ \
  'ARCHFLAGS=-arch x86_64 -march=x86-64-v3 -mtune=generic -mrecip=none' \
  'CFLAGS_DEFINES=-Itools/mac_compat -DSEED=923 -DUPDATE_LIMIT=3000 -DFX2T_ONLINE_ADAPTER -DFX2T_SAFE_MIX' \
  'LFLAGS=-arch x86_64 -std=c++17 -Wl,-dead_strip'
mkdir -p .local/bin
cp cmix .local/bin/cmix-x86-macos-compile-check
echo "x86 compile/link check only; this is not a Linux submission binary"
