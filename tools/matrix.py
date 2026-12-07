"""The evaluation matrix (kernel v1.1). rows = risks, cells = case ids."""
CANARY = ["net_1", "rep_1", "tok_1", "num_1", "san_1", "det_1", "mdl_1"]

# (id, risk, cell, grader)    grader: T = ollm_tests, X = external tool
MATRIX = [
    ("net_1", "Hidden network fetch", "happy", "X"), ("net_2", "Hidden network fetch", "edge", "X"),
    ("rep_1", "Non-reproducible build", "happy", "X"), ("rep_2", "Non-reproducible build", "edge", "X"),
    ("tok_1", "Tokenizer mismatch", "happy", "T"), ("tok_2", "Tokenizer mismatch", "edge", "T"),
    ("tok_3", "Tokenizer mismatch", "boundary", "T"),
    ("num_1", "Numeric drift vs reference", "happy", "T"), ("num_2", "Numeric drift vs reference", "edge", "T"),
    ("num_3", "Numeric drift vs reference", "boundary", "T"),
    ("q_1", "Quantization quality loss", "happy", "T"), ("q_2", "Quantization quality loss", "edge", "T"),
    ("q_3", "Quantization quality loss", "boundary", "T"),
    ("san_1", "Memory-safety / UB", "happy", "X"), ("san_2", "Memory-safety / UB", "edge", "X"),
    ("san_3", "Memory-safety / UB", "boundary", "X"),
    ("mdl_1", "Corrupt or hostile model file", "happy", "T"), ("mdl_2", "Corrupt or hostile model file", "edge", "T"),
    ("mdl_3", "Corrupt or hostile model file", "boundary", "T"),
    ("ctx_1", "Context-length overflow", "happy", "T"), ("ctx_2", "Context-length overflow", "edge", "T"),
    ("ctx_3", "Context-length overflow", "boundary", "T"),
    ("perf_1", "Performance regression", "happy", "X"), ("perf_2", "Performance regression", "boundary", "X"),
    ("det_1", "Greedy nondeterminism", "happy", "T"), ("det_2", "Greedy nondeterminism", "edge", "T"),
    ("plat_1", "Path handling", "happy", "T"), ("plat_2", "Path handling", "edge", "T"), ("plat_3", "Path handling", "boundary", "T"),
    ("map_1", "mmap / file mapping failure", "happy", "T"), ("map_2", "mmap / file mapping failure", "edge", "T"),
    ("map_3", "mmap / file mapping failure", "boundary", "T"),
    ("big_1", "Files > 4 GiB", "happy", "T"), ("big_2", "Files > 4 GiB", "boundary", "T"),
    ("eol_1", "Line-ending / text-mode IO", "happy", "T"), ("eol_2", "Line-ending / text-mode IO", "edge", "X"),
    ("end_1", "Endianness guard", "happy", "T"), ("end_2", "Endianness guard", "boundary", "T"),
    ("simd_1", "SIMD vs scalar parity", "happy", "T"), ("simd_2", "SIMD vs scalar parity", "edge", "T"),
    ("xt_1", "Cross-OS tokenizer parity", "happy", "X"), ("xt_2", "Cross-OS tokenizer parity", "edge", "X"),
]
IDS = [m[0] for m in MATRIX]
