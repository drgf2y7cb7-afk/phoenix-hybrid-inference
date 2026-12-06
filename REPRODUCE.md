# Reproduction guide

Run commands from a **disposable workspace**, not an installed assistant tree. Use Git, Python 3 and a separate Linux NVIDIA test host. Do not run benchmark arms concurrently. These instructions distinguish the checked source path from the unqualified cold build.

## 1. Reconstruct the source (checked)

Set RELEASE to the unpacked checkpoint directory. From a separate parent directory:

```bash
export RELEASE=/absolute/path/to/phoenix-hybrid-inference
(cd "$RELEASE" && sha256sum -c SHA256SUMS.txt)
git clone https://github.com/iamwavecut/ninfer-all.git ninfer-phoenix-test
cd ninfer-phoenix-test
git checkout --detach cd09a9043d639a0eeadd315f60e6db1c4c4542f1
git submodule update --init --recursive
git apply --check "$RELEASE/patches/gemma.patch"
git apply "$RELEASE/patches/gemma.patch"
python3 "$RELEASE/scripts/verify_source.py" .
git apply --check "$RELEASE/patches/modified-file-notices.patch"
git apply "$RELEASE/patches/modified-file-notices.patch"
```

The first patch preserves the exact tested source bytes and may include inherited foundation changes. Do not stack another experimental patch. The second adds per-file modification notices only; apply after verifying exact bytes. The detached tree retains upstream history and license files.

## 2. Build and prepare the artifact (candidate recipe, not cold-qualified)

Follow the pinned upstream [Linux build](https://github.com/iamwavecut/ninfer-all/blob/cd09a9043d639a0eeadd315f60e6db1c4c4542f1/docs/build-linux.md#native-ubuntu-2404-build) for compiler/dependency setup and pinned media source fetching. The lab's incremental build used CUDA 12.9.86 and GCC 14. For the 2070 and 4060, use native targets 75 and 89, not 61. Example after setting the documented compiler variables and fetching the media sources:

```bash
cmake -S . -B build-phoenix -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES='75;89' \
  -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=ON -DNINFER_BUILD_BENCHMARKS=OFF
cmake --build build-phoenix --parallel 2 --target ninfer-serve ninfer_gemma4_adaptive_real_test
```

Use your lawfully obtained matching UD-IQ4_XS artifact and matching model metadata. Upstream documents how to [convert a Gemma GGUF](https://github.com/iamwavecut/ninfer-all/blob/cd09a9043d639a0eeadd315f60e6db1c4c4542f1/docs/gemma4.md#converting). Its example uses Q4_0; substituting that example would change this benchmark. For a fresh conversion, pass your exact UD-IQ4_XS GGUF to the `gemma4_gguf` recipe, use the text component, and record the source and converted SHA-256 and metadata revision. An independently verified public digest for the historical converted artifact is not supplied; treat a fresh conversion as a new run, not bit-identical evidence.

## 3. Run the direct-engine protocol (harness dry-run checked)

Identify UUIDs with `nvidia-smi -L`. Use the 4060 first and 2070 second. Populate BIN, MODEL, GPU_4060 and GPU_2070 with absolute paths or the reported UUIDs as appropriate. For a separate host with no other GPU workload:

```bash
export BIN="$PWD/build-phoenix/apps/ninfer-serve"
export MODEL=/absolute/path/to/Gemma-4-26B-A4B-it-UD-IQ4_XS-text.ninfer
export GPU_4060=GPU-replace-with-4060-uuid
export GPU_2070=GPU-replace-with-2070-uuid
export NINFER_GEMMA_DECODE_WORKSPACE_LOAN=0
export NINFER_GEMMA_ROUTE_HISTORY=0
export NINFER_GEMMA_ROUTE_PREWARM_MIB=0
python3 "$RELEASE/scripts/benchmark.py" dual --suite protocol \
  --binary "$BIN" --model "$MODEL" --visible-devices "$GPU_4060,$GPU_2070" \
  --policy auto --threshold 2048 --split 1,1 --dest "$PWD/control-results" --dry-run
```

Inspect the printed launch command. On a suitable isolated system, remove `--dry-run` for the control, then repeat with `NINFER_GEMMA_DECODE_WORKSPACE_LOAN=1`, `NINFER_GEMMA_ROUTE_HISTORY=1`, prewarm still zero, and a new destination. Do not stop other services just to make the test run. Use a shared lock if the host has multiple experiment users and give the runner any protected user services via `--protected-service UNIT`. The runner refuses other GPU compute or a detected compilation, binds loopback, and stops only its own server. Preserve case timing and correctness, not just decode rates; the harness outputs local diagnostics that must be sanitized before redistribution.

An independent correctness gate is available via the `ninfer_gemma4_adaptive_real_test` target and `NINFER_GEMMA_ARTIFACT` environment variable. Use the same UUID order and experiment flags. Inspect its return code **and** the execution log: skipped checks are not a pass. The coding suite captures an answer; it does not grade that answer automatically. Apply its proposed diff only to a disposable copy of the included fixture, and run that copy's seven fixed tests. Capture exact outputs, finish reasons and any framing-only normalization. This checkpoint includes no test on the 1080 Ti for Gemma.
