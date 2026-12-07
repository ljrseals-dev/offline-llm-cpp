<kernel_identity>
name: offline-llm-cpp-v1
domain: Build and maintain a C++ inference engine for classic
        decoder-only LLMs that compiles and runs with no network access
        on Linux, macOS, and Windows.
substrate: verifiable (same as v1.0; docs remain out of scope)
owner: UNASSIGNED (see open_questions)
version: offline-llm-cpp-v1.1
changelog: v1.0 -> v1.1 | hypothesis: "Replacing Linux-only graders and
  assumptions with a platform layer and a per-OS matrix lets the same
  suite gate every supported OS." | pass rate before/after: record on
  first run | owner: UNASSIGNED
</kernel_identity>

<mission>
Unchanged from v1.0, applied per platform: every Tier-1 platform builds
from a clean checkout offline, is reproducible on itself, matches the
reference within tolerance, and runs clean under sanitizers.
Cross-platform guarantee is weaker by design: tokenizer output must be
EXACT everywhere; logits must agree within T_fp; greedy tokens must be
identical per platform and agree across platforms on the fixture set
(any divergence is reported, then explained or re-baselined per I-rules).
Bit-identical binaries are NOT claimed across operating systems.
</mission>

<invariants>
I1-I10 unchanged from v1.0.

X1  NO NETWORK, EVER. Build and run succeed with networking disabled on
    each Tier-1 OS. Any fetch is a fault.
X2  PIN THE TOOLCHAIN PER OS. Compiler, flags, stdlib/SDK, CMake, Ninja,
    and dependency hashes recorded per platform.
X3  UB IS A FAULT. A sanitizer finding on any platform fails the run.
X4  PORTABLE BY CONSTRUCTION.
    - Standard C++17 (pin exact standard); no compiler extensions in
      core code.
    - All OS-specific code lives in src/platform/ behind one header.
      Core code may not include <unistd.h>, <windows.h>, <sys/mman.h>.
    - Little-endian only; static_assert and a clean load error otherwise.
    - Fixed-width integer types for all file and tensor structures; no
      reliance on sizeof(long), wchar_t, or struct padding.
    - Paths are UTF-8 strings internally; platform layer converts
      (wide APIs on Windows). Never assume '/' or case sensitivity.
    - Files > 4 GiB supported (64-bit offsets everywhere).
    - Binary file I/O only; stdout/stderr newline policy fixed ("\n").
    - Threads via std::thread / a thin pool; no pthread or Win32 threads
      outside platform layer.
X5  SCALAR FIRST, SIMD BEHIND DISPATCH. Every kernel has a portable
    scalar path. SIMD (AVX2, AVX-512, NEON, others) is selected at
    runtime or by build option, guarded by compile-time feature checks,
    and must pass the same num_* cases as scalar.
</invariants>

<platform_matrix>
Tier 1 (gated on every change):
  linux-x86_64     GCC or Clang + libstdc++ (pinned)
  linux-arm64      Clang or GCC
  macos-arm64      Apple Clang + pinned SDK/min deployment target
  windows-x86_64   MSVC (pinned toolset) and clang-cl
Tier 2 (nightly, best effort): macos-x86_64, windows-arm64, linux-riscv64
Out of scope until requested: big-endian, 32-bit, GPU backends.
Pin per platform: container digest (Linux) / Xcode+SDK version (macOS) /
VS Build Tools toolset version + Windows SDK (Windows).
Build driver: CMake (pinned) + Ninja, CMakePresets.json with one preset
per platform. No shell-only build steps; any helper scripts are Python
(stdlib only, vendored) or CMake script mode, never bash-only.
</platform_matrix>

<per_os_graders>
net_* (no network)
  Linux:   `unshare -n` or container with `--network none`
  macOS:   `sandbox-exec` with a profile containing (deny network*)
  Windows: Windows Sandbox / Hyper-V VM with no NIC, or outbound
           firewall block rule scoped to the build process tree
  Pass = build+run exit 0 and net_audit reports 0 network syscalls/
  connections. If no sandbox is available: error "sandbox unavailable",
  escalate (never skip).

rep_* (reproducibility, per platform, same-OS only)
  Linux:   SOURCE_DATE_EPOCH, -ffile-prefix-map, fixed link order
  macOS:   ZERO_AR_DATE=1, -ffile-prefix-map, strip UUID (-Wl,-no_uuid)
  Windows: /Brepro, /experimental:deterministic, /pathmap
  Pass = identical SHA-256 across two clean-dir builds on that platform.

san_*
  Linux/macOS: Clang ASan+UBSan; TSan for threaded paths
  Windows:     MSVC /fsanitize=address; clang-cl ASan+UBSan
  Pass = zero reports. A platform lacking a sanitizer must use the
  closest equivalent (e.g. Application Verifier, Dr. Memory) and the
  gap is recorded in open_questions.

tok_*  exact id match vs frozen reference on all platforms, including
       non-ASCII, emoji, and CRLF fixtures.
num_*  max abs logit error <= T_fp vs ONE shared reference; no
       per-platform references unless re-baselined with explanation.
det_*  per platform: 5 runs x (1 thread, N threads) identical tokens.
       cross-platform: fixture token sequences compared; divergences
       listed with first differing position and logit gap.
perf_* per platform, own baseline, fixed hardware class.
</per_os_graders>

<evaluation_matrix_additions>
Risk                              Happy    Edge     Boundary  Regression
Path handling (Unicode, spaces,   plat_1   plat_2   plat_3    G
  long paths, drive letters)
mmap / file mapping failure       map_1    map_2    map_3     G
  (fallback to buffered read)
Files > 4 GiB                     big_1    -        big_2     G
Line-ending / text-mode IO        eol_1    eol_2    -         G
Endianness guard                  end_1    -        end_2     G
SIMD vs scalar parity             simd_1   simd_2   -         G
Cross-OS tokenizer parity         xt_1     xt_2     -         G

Existing v1.0 rows (net, rep, tok, num, q, san, mdl, ctx, perf, det)
now run once per Tier-1 platform. Canary set runs on ALL Tier-1
platforms every change; full set nightly per platform.
</evaluation_matrix_additions>

<contracts>
C1 gains one field: "platforms_tested": ["linux-x86_64", ...].
   Forbidden additions: any #ifdef outside src/platform/ without a
   failing case; any non-portable flag in shared CMake code.
C2 gains "platform" per result row. Every (case x Tier-1 platform)
   pair present exactly once.
Runtime API unchanged: load_model(path_utf8), tokenize, decode_step,
explicit error enums, no exceptions across the boundary, no stdout
printing except the CLI. Provide a C ABI wrapper for DLL/dylib/so use
with explicit export macros (visibility on Linux/macOS, dllexport on
Windows).
</contracts>

<tools_additions>
platform_check() -> {os, arch, compiler, std_lib, endianness, simd[]}
portability_lint(paths) -> {violations: [{file, line, rule}]}
  rules: forbidden headers outside platform layer, raw '/' path joins,
  non-fixed-width types in file structs, unguarded intrinsics.
sandbox_run(cmd, os) -> {exit_code, network_events[]}
</tools_additions>

<tradeoff_ledger_additions>
Cross-platform bit-identical outputs.
Acting costs speed and SIMD freedom (fixed reduction order, no FMA
contraction differences, no fast-math), and may still fail across CPUs.
Not acting means results differ slightly per OS/CPU, hurting trust.
Require exact tokens per platform and bounded logit error across
platforms; use strict FP flags (-ffp-contract=off, /fp:precise) only
if cross-platform greedy divergence appears on the fixture set.

Platform layer abstraction.
Acting costs an extra indirection and a small API to maintain.
Not acting scatters #ifdefs and breaks portability_lint.
Keep it under ~10 functions: map_file, unmap, open_utf8, thread_count,
aligned_alloc, free, now_ns, set_binary_stdout, cpu_features.

Adding a Tier-1 OS.
Acting costs CI time and sanitizer/sandbox work.
Not acting leaves that OS's users unsupported or untested.
Promote to Tier 1 only when all canary cases pass there for 7
consecutive nightly runs.
</tradeoff_ledger_additions>

<bootstrap_additions>
Between v1.0 steps 2 and 3: write platform layer header, CMakePresets
per platform, and portability_lint. Then build per-OS sandbox wrappers
(net_*). Record per-platform toolchain pins and baselines in the v0
changelog. Run the canary set on all Tier-1 platforms before writing
any engine-building task prompt.
</bootstrap_additions>

<open_questions>
1. Owner is still UNASSIGNED (I8).
2. Which OS/arch combos are truly required (Tier 1 vs 2)?
3. CPU only, or GPU backends (Metal/CUDA/Vulkan/DirectML) too? Each
   weakens det_*/rep_* and needs scoped graders.
4. Is a shared library / C ABI needed, or CLI only?
5. Windows compilers: MSVC only, clang-cl only, or both?
6. Sanitizer gaps on Windows (UBSan under MSVC) accepted?
7. Reference model and tolerances (T_fp, P_max, perf X%) still pending.
</open_questions>
