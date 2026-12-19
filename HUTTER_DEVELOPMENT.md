# Development toward a qualifying submission

**No new Hutter Prize improvement or eligibility claim has been established.**
This branch starts from Jesus Mejuto's `fx2-cmix-T-ft8`, commit
`6799899710f83c6d9c62fdb742ddbf489443671f`, retaining the upstream authorship and
GPL license. The original README's sizes are historical baseline measurements,
not measurements of a new submission built from this branch.

## Target and accounting

Checked 2026-12-19 against the [official record page](https://www.hutter1.net/prize/index.htm)
and [detailed rules](https://hutter1.net/prize/hrules.htm):

| Baseline | Total bytes | Maximum integer size strictly more than 1% smaller |
|---|---:|---:|
| Accepted fx2-cmix-T record | 100,424,672 | 99,420,425 |
| This repository's reported ft8 submission | 100,367,271 | **99,363,598** |

The development target is the stricter **99,363,598 total bytes**, including the
compressor, self-extracting archive and any charged options. Size is measured
from final artifacts, never inferred from model loss or an enwik6 archive.
The validator conservatively charges two bytes for `-e` by default; increase
`--option-bytes` if additional required options are introduced.

The full input is exactly 1,000,000,000 bytes, SHA-256
`159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`.
Programs must run on Linux/Windows x86, without extra model files or network
input. Evaluation cannot use a GPU. The detailed time bound is `70000 / T`
hours per program, where T is the machine's Geekbench5 score. This branch's
validator pins one CPU and uses its measured single-core score, with 10 GB RAM
and 100 GB temporary disk ceilings in decimal bytes.

The committee makes the final eligibility decision. A technical test pass does
not establish publication requirements, agreement among authors, current-record
priority, or completion of the public-comment and independent-verification process.

## Lessons transferred from previous experiments

- Llama 3.1 8B Q4 compressed enwik6 to 68,962 bytes with exact independent decoding,
  but its required shared model/tokenizer occupied 4,526,677,433 bytes. Those files
  were excluded under that experiment's accounting. They cannot be silently
  excluded from a prize submission. The 8B runtime also used an Apple GPU.
- The previous 9.68M-total-parameter distilled Qwen student produced 239,642 bytes,
  missing the requested 173,431-byte enwik6 reference. Large-model success did not
  survive that particular distillation/training budget. No compact-model result
  is promoted merely from a teacher's cross entropy.
- This repository already solves vocabulary size and CPU cost differently: a
  205-symbol byte predictor operates on dictionary-transformed text and consumes
  PPMD priors. Large BPE-tokenizer language models cannot simply be substituted
  into that representation. The pretrained 6M Q4 byte model remains the backbone.
- Small causal residual heads can be trained from decoded history, so the decoder
  reconstructs their state without an external file-specific checkpoint. This is
  the first experiment ported here. Its memory and runtime cost still have to be
  measured in the complete compressor, including the downstream mixers.
- All tested improvements require real independent decoding and probability-trace
  checks. Numerical changes, half conversion, resets and compiler settings can
  desynchronize arithmetic coders. The upstream Linux AVX2 and reciprocal-estimate
  guards remain in place.

## Experimental online head

`src/models/online-adapter.cpp` implements `U tanh(V h) + bias` on the frozen
transformer's final normalized 192-dimensional hidden state, with rank 8 and
205 output symbols: 3,381 learned float parameters. Integer PRNG initialization
is deterministic; output weights and bias start at zero. Initial predictions
are unchanged until the first completed batch.

Only already decoded targets update the head. Gradients accumulate for 32
observations; Adam uses learning rate 0.0003, beta1=0, beta2=0.9999, epsilon
1e-8 and gradient clipping at 0.25. This first version omits replay to bound CPU
overhead. Article-start rows that come from PPMD bypass the head and are not
used as if the transformer had predicted them. The head persists causally across
articles; the backbone's original article reset behavior is preserved.

The experiment is **off by default**. Enable it with
`EXTRA_DEFINES=-DFX2T_ONLINE_ADAPTER` during the existing Linux packaging build.
The adapter is compiled outside the fast-math/PGO/LTO group with FMA contraction
disabled. The pretrained weights blob is unchanged. There is no teacher dependency
in the resulting runtime.

The optional `FX2T_SAFE_MIX` build maintains a Bayesian mixture of the unchanged
and adapted predictions, with a vanishing fixed share. Both versions passed
independent byte decoding and identical encode/decode probability traces. On two
64K component slices the ungated head reduced transformer loss by only 0.044%
and 0.026%. Their full-ensemble fixture archives both tied baseline at 6,060
bytes (ungated and gated), with exact decoding and matching traces.
A calibration scale selected on the first slice improved the second
slice by 0.028%. These small changes do not establish the requested improvement.

## Mixed precision output head

Only the final 205 by 192 output matrix is refined from weights in `[-7,7]` to
`[-63,63]`. All backbone weights, activation quantizers and article resets stay
fixed. Expanding the original integer weights by eight and dividing their BF16
row scales by eight preserves dequantized weights exactly. A 64K native codec
probe confirmed the expanded head's entire probability trace matches baseline.

The old dense kernel accumulates six chunks in int16 and cannot accept these
larger weights. `qgemv_f32_wide192` widens each chunk to int32 immediately. Its
pairwise unsigned-byte products remain bounded by `2*255*63 = 32130`. A scalar
oracle test covers 200 cases, including extreme activations/weights; another
test checks bit-identical expansion of the Q4 head. The original kernel remains
selected for the original weights. Sparse/backbone kernels retain Q4 bounds.

`--save-transformer-features` exports records containing one validity byte plus
192 biased-u8 inputs to the output projection. A row predicts the **next** byte;
PPMD fallback rows and initial burn-in are excluded from training. These component
fixtures use token indices as a 205-symbol alphabet with `-n` framing; their PPMD
context starts fresh for each slice. They are not a replay of the full raw-byte
stream or its persistent PPMD state. The feature
cache fingerprints its executable, weights, fixtures and probability traces.
Only 39,360 output parameters are trained, with fixed scales and straight-through
integer rounding. Training may use MPS; neither the teacher nor a GPU is a runtime
dependency. Tensor packaging now imports portable NumPy I/O without importing
the original CUDA/FLA training model.

The C++ compressed-weight reader recovered all 434 tensors (39,588,806 payload
bytes) bit-identically from the second mixed precision blob. NumPy tests also
check signed Q7 values and BF16 scale bits through raw and compressed formats.

The first candidate used two 262,144-token training slices, six epochs, and two
separate 131,072-token confirmation slices. Transformer losses improved by
0.55% and 1.66% on those confirmation slices. These are component losses, **not
full CMIX archive improvements**. The compressed candidate blob is 2,949,776
bytes versus 2,934,692 for baseline: an extra 30,168 bytes when embedded in both
final artifacts, before executable-size changes. Native codec checks and a
broader, byte-stratified experiment are recorded separately. No candidate replaces
the default pretrained model based on these component results.

The first **full ensemble** slice grew from 6,060 to 6,075 bytes (+0.25%), with
exact independent decoding and matching prediction traces. This is why a better
transformer loss alone cannot promote a candidate. The second output-head run
used four 262,144-token training slices spread by byte position, 20 epochs, and
four separate 65,536-token confirmation slices. Changes in transformer loss
were +0.068%, -0.112%, -0.085% and -1.395%. Those uneven results also fail to
demonstrate the requested improvement. The larger blob is 2,949,972 bytes.
Its full-ensemble check on confirmation slice 0 grew from 17,072 to 17,182 bytes
(+0.64%), again with exact decoding and matching traces. Both fixed-head
candidates remain rejected for promotion.

An offline screen of a full causal linear head at learning rates 0.0001, 0.0003
and 0.001 made every confirmation slice worse (about +0.07% to +4.96% loss).
It remains an approximate diagnostic: cached rounded probabilities stand in
for the original unrounded probabilities. No new runtime path was added for
this rejected idea. See `reports/hutter-development-2026-12-19.json` for the
measured evidence and explicit scope of each test.

Reproduction commands (use a Python environment with NumPy and PyTorch):

The experiments used Python 3.12.13, NumPy 2.2.6 and PyTorch 2.8.0. These are
offline training/development dependencies; the packaged decoder needs none of them.

```sh
python -m pysrc.weights_compress decompress models/6m-q4-fp32.tfwc2 .local/reference-weights.bin
python tools/cache_head_features.py --stream-dir experiments/mac-stream-v2 \
  --output experiments/head-cache-new --byte-stratified --confirmation-length 65536
python tools/train_output_head.py --cache experiments/head-cache-new \
  --reference .local/reference-weights.bin --output experiments/head-training-new
python -m pysrc.weights_compress compress experiments/head-training-new/trained-q7.bin \
  experiments/head-training-new/trained-q7.tfwc2
python tools/verify_output_head.py --cache experiments/head-cache-new \
  --training experiments/head-training-new \
  --stream experiments/mac-stream-v2/ppmd-bytes.uint8 \
  --weights experiments/head-training-new/trained-q7.tfwc2 \
  --output experiments/head-verification-new
```

## Preprocessing correctness

Two entity-normalization loops relied on signed overflow in `k*256+' '`. At
optimization, the Apple compiler removed matching branches and produced an
incorrect 206-symbol stream. Explicit unsigned modulo arithmetic restores the
intended windows. The regression fixture passes at `-O3` with signed-overflow
sanitization. This does not claim the upstream preprocessor is otherwise free
of undefined behavior; legacy unaligned integer loads remain.

The corrected full preprocessing produces 586,459,020 token indices, all in
`[0,204]`, matching the published archive's length and vocabulary. Token SHA-256
is `0ba4e4cff0375a4a21892562df7585fffa8baa4a9e44ac02e69ed9dea5e74d0d`.
This restores baseline behavior; it is not counted as a compression improvement.

## Mac development

The user selected this Apple M4/16 GB Mac for development and requested Linux
validation scripts. It cannot directly execute Linux x86 binaries. The native
development build uses a pinned SIMDe checkout to exercise the C++ prediction
pipeline. ARM-only fallbacks replace one inline AVX2 assembly sweep and timing
instructions; optional glibc heap trimming and huge-page hints are omitted.
The F16C bulk conversion path is emulated so the scalar-tail rounding convention
is preserved. Linux submission builds do not include the compatibility headers.

```sh
sh tools/build_mac_dev.sh baseline
sh tools/build_mac_dev.sh online
sh tools/build_mac_dev.sh gated
clang++ -std=c++17 -O2 -ffp-contract=off tests/online_adapter_test.cpp \
  src/models/online-adapter.cpp -o .local/online-adapter-test
.local/online-adapter-test
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 tools/mac_roundtrip_probe.py --output experiments/mac-probe-new
python3 tools/prepare_mac_stream.py --output experiments/mac-stream-v2
```

The integrated probe uses a clearly labeled synthetic 205-symbol input to exercise
the fixed vocabulary and 1024-position attention-window transition. It runs the
PPMD+transformer path and verifies exact decoded bytes and the full dumped
float16 prediction trace. Upstream `--transformer-only` codes its transport
archive with **PPMD**, while separately scoring/tracing the transformer. Its
archive sizes cannot measure a head's compression gain. It is **not** a full
CMIX-ensemble benchmark, an enwik9 result, or evidence of a 1% prize improvement.
The command-line validator now admits matching model-only `-d` tests; compression-
only extraction options are still rejected when decoding.

`tools/mac_fullmix_probe.py` omits `--transformer-only`, so its archive sizes
actually exercise all 461 model outputs and the downstream mixers. It has a
sampled development RSS cap to coexist with the user's ongoing Llama benchmark.
The capped fixture run is not a substitute for the Linux cgroup resource test.

## Full Linux validation

1. Build on Linux x86-64 with the upstream toolchain and packaging prerequisites:

```sh
bash tools/build_linux_candidate.sh baseline
# Optional experiment; its weight blob is embedded, never shared at runtime:
# babash tools/build_linux_candidate.sh baseline models/EXPERIMENTAL.tfwc2
python3 tools/prepare_enwik9.py --data data
```

2. Provide a native Linux test host with `bwrap`, `taskset`, a writable delegated
cgroup v2 parent with the memory controller enabled, `memory.peak`, and cgroup
kill support. These are validator-host tools, not dependencies installed by the
decoder. Use a dedicated temporary filesystem with capacity at most
100,000,000,000 bytes. A bounded filesystem enforces disk capacity; polling alone
would miss brief disk peaks. All writeable sandbox locations are either that
filesystem or private tmpfs charged to the memory cgroup.

3. Supply the host's actual Geekbench5 single-core score, replacing placeholders:

```sh
python3 tools/validate_linux.py \
  --compressor candidates/baseline/cmix --enwik9 data/enwik9 \
  --output /mnt/bounded-hutter-test/candidate-v1 \
  --cgroup-parent /sys/fs/cgroup/USER-DELEGATED \
  --geekbench5-single-core ACTUAL_MEASURED_SCORE
```

Compression and decompression run in separate private filesystem/network/device
namespaces. The decoder receives only `archive9`; the original input, compressor
temporary files and external weights are absent. The cgroup enforces 10 GB RAM,
disables swap and records peak memory and CPU usage for the entire process tree.
Single-CPU affinity propagates to children. The validator checks the machine-
specific wall-time limit and records disk peaks and commands.

`technical-audit.json` only passes when exact full enwik9 recovery, required
resource evidence, Linux x86 artifacts, artifact fingerprints and the strict
total-size threshold all pass. A small-file result, Mac binary, missing resource
measurement or external shared-model setup cannot pass. Recheck the official
record/rules before any public submission. Final native Linux execution and
cross-CPU decoding remain pending; the Linux orchestration is not claimed to
have been executed on this Mac.

Direct pushes to `mejutoco/fx2-cmix-T-ft8` returned HTTP 403 for the current
GitHub account. The development branch `codex/hutter-compliant-improvement`
is prepared for publication through the
[development fork](https://github.com/arnav-khanna/fx2-cmix-T-ft8).
No submission to the prize committee has been made.
