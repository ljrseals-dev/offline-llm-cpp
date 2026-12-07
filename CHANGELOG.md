# Changelog (kernel format: date | version | one-sentence hypothesis | pass rate before | after | owner)

2026-12-07 | offline-llm-cpp-v1.1 | Replacing Linux-only assumptions with a platform layer and a per-OS
matrix lets one suite gate every supported OS. | before: n/a (no prior engine) |
after: linux-x86_64-gnu13: 40 pass / 0 fail / 2 skip (xt_1, xt_2 need a 2nd platform; GCC-vs-Clang proxy: 2/2) |
owner: UNASSIGNED

Recorded in this version (frozen within the suite version):
- T_fp = 1e-4 (max abs logit error vs float64 reference; observed worst 1.6e-5)
- P_max = 2% (|ppl_q8 - ppl_f32| / ppl_f32; observed 0.38%)
- perf gate: -30% vs per-platform baseline in baselines/<platform>.json
- Toolchain pin on the authoring machine: GCC 13.3.0, Clang 18.1.3, CMake 3.28.3, Ninja, Python 3.13 (numpy only for fixture generation)
- Reference model: seeded random 2-layer decoder (dim 64, GQA 4/2 heads, ffn 128, ctx 64, vocab 352), f32 + q8_0
