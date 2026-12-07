# offline-llm-cpp v1.1

A small, dependency-free C++17 inference engine for dense decoder-only LLMs (RMSNorm, RoPE, GQA
attention, SwiGLU; f32 and q8_0 weights; byte-level BPE) built to the contract in `KERNEL.md`.
It builds and runs with **no network** on Linux, macOS and Windows and comes with the evaluator
that gates it. A shared-library C ABI (`include/ollm/ollm.h`) and a CLI (`ollm`) are provided.

## Build and run

    cmake --list-presets                               # presets valid on this OS
    cmake --preset linux-gcc-release && cmake --build build/linux-gcc-release
    build/linux-gcc-release/ollm_tests                 # 30 in-process cases
    build/linux-gcc-release/ollm info fixtures/model_f32.ollm
    build/linux-gcc-release/ollm gen fixtures/model_f32.ollm --text "the quick" -n 8

Presets: `linux-{gcc,clang}-{release,asan,tsan}`, `macos-arm64-{release,asan,tsan}`,
`windows-msvc-{release,asan}`, `windows-clangcl-release`. Windows presets need a developer prompt
(`vcvars64`) so `cl`/`clang-cl` and Ninja are on PATH.

## Evaluate (the kernel's loop)

    python tools/run_suite.py --preset linux-gcc-release \
        --asan-preset linux-gcc-asan --tsan-preset linux-gcc-tsan --mode full --out reports/me.json
    python tools/run_suite.py --preset ... --mode canary      # net_1 rep_1 tok_1 num_1 san_1 det_1 mdl_1

The report is contract C2: every matrix case exactly once, per platform, with evidence. A skip is
never a pass, and in canary/strict mode a skip fails. Cross-OS parity (xt_1/xt_2): run the suite on two
platforms, then `python tools/xplat_compare.py reports/xplat-A.txt reports/xplat-B.txt`
(or pass `--xplat-other` to `run_suite.py`).

| Tool | Role |
|---|---|
| `tools/run_suite.py` | build_offline + all graders + C2 report |
| `tools/sandbox_run.py` | no-network sandbox (unshare / sandbox-exec / asserted VM) with a connection self-check |
| `tools/repro_check.py` | rep_1/rep_2 (different build dir, different source path) |
| `tools/portability_lint.py` | X4 rules + static network lint (net_2) |
| `tools/xplat_compare.py` | cross-OS tokenizer/greedy/logit parity |
| `tools/gen_fixtures.py`, `reference.py` | independent float64 reference + frozen fixtures (needs numpy; not needed to build/run) |

## Layout

    include/ollm/ollm.h     public C ABI (the only exported symbols)
    src/platform/           ALL OS-specific code (mmap, UTF-8/long paths, binary stdio, cpuid)
    src/core/               tokenizer, model loader (validating), kernels (+AVX2/NEON), thread pool, engine
    src/api/, src/cli/      C ABI wrappers (no exception crosses), CLI (the only thing that prints)
    tests/                  ollm_tests (case-per-matrix-cell) + C99 header check + allocation tracker
    fixtures/               frozen model (f32+q8), cases, SHA-256 manifest
    baselines/              per-platform perf baselines (recorded on first run)

Model format ("OLLM" v1): 64-byte little-endian header, BPE merge table, then 32-byte-aligned tensors.
The loader derives the exact required file size with overflow-checked 64-bit math before touching any tensor.

## What has and has not been verified

Verified on **linux-x86_64 (GCC 13.3, Clang 18.1)**: full matrix 40 pass / 0 fail; 2 skips are xt_1/xt_2
(need a second platform; a GCC-vs-Clang run shows 0 mismatches and 0 logit difference). Engine output matches an
independent float64 implementation (max logit error 1.6e-5 vs T_fp 1e-4; greedy tokens identical).
ASan+UBSan (incl. 4000-mutant header fuzz) and TSan are clean. Six deliberately broken engines (wrong attention scale, context off-by-one, ignored q8 scale, accepted trailing bytes, accepted duplicate merges, swapped RoPE) were each caught by the expected cases. A seventh (a tokenizer that never terminates) hangs rather than fails: only the harness timeout catches it, there is no per-case watchdog yet.

**Not verified (written but never compiled or run):** everything under Windows (`platform_win32.cpp`,
MSVC/clang-cl flags, long-path prefixing, DLL export), macOS (`sandbox-exec`, `-Wl,-no_uuid`), and the
ARM NEON kernel. Treat the first CI run on those platforms as the real test; expect small fixes.
Windows `net_1` is only as strong as the firewall rule or VM the runner provides (the connection probe
must fail, otherwise the grader errors rather than passing).

## Known limits

- BPE encode is O(n x passes) worst case; fine for prompts, quadratic on huge hostile inputs.
- A mapped model file truncated by another process while in use can SIGBUS/fault; use `OLLM_LOAD_NO_MMAP` for untrusted storage.
- q8 dot products are scalar (SIMD covers f32 dots, incl. attention); no GPU; little-endian, 64-bit only.
- The reference model is random-weight and tiny: its perplexity (~1e5) is meaningless as quality, only valid as a *delta* between f32 and q8.
  T_fp, P_max and the perf gate are placeholders until a real reference model is chosen (kernel open question 7).
- MSVC has no UBSan/TSan: recorded gap (san_3 is a skip there, and skips fail canary/strict runs, so decide per platform).
- Owner is still UNASSIGNED (invariant I8).
