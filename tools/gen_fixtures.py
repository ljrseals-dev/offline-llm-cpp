#!/usr/bin/env python3
"""Generate the tiny frozen reference model (f32 + q8_0) and all fixtures.

Deterministic (seeded). Output is checked in; re-running must reproduce the
SHA-256 values in fixtures/MANIFEST.sha256 (tools/check_fixtures.py verifies).
numpy is needed only here.
"""
import hashlib
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as ref  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures")
SEED = 20260101
DIM, LAYERS, HEADS, KV, FFN, CTX = 64, 2, 4, 2, 128, 64
N_MERGES = 96

TRAIN = (
    "the quick brown fox jumps over the lazy dog. the dog barks; the fox runs away.\n"
    "offline inference means no network: build, load, tokenize, decode. \n"
    "tokens are bytes, merges build longer pieces, and attention mixes them. "
    "café naïve 日本語 \U0001f600 line one\r\nline two\r\n"
) * 6


def train_bpe(data: bytes, n):
    ids, merges = list(data), []
    for _ in range(n):
        counts = {}
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
        if not counts:
            break
        best = max(sorted(counts), key=lambda p: counts[p])  # deterministic tie-break
        new, out, i = 256 + len(merges), [], 0
        merges.append(best)
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return merges


def quantize_q8(m):
    rows, cols = m.shape
    nb = cols // 32
    out = bytearray()
    for r in range(rows):
        for b in range(nb):
            blk = m[r, b * 32:(b + 1) * 32].astype(np.float32)
            amax = float(np.abs(blk).max())
            scale = np.float32(amax / 127.0) if amax > 0 else np.float32(1.0)
            q = np.clip(np.rint(blk / scale), -127, 127).astype(np.int8)
            out += struct.pack("<f", float(scale)) + q.tobytes()
    return bytes(out)


def write_model(path, dtype, merges, tensors):
    n = len(merges)
    hdr = b"OLLM" + struct.pack("<9I", 1, dtype, 256 + n, DIM, LAYERS, HEADS, KV, FFN, CTX)
    hdr += struct.pack("<2f", 10000.0, 1e-5) + struct.pack("<IIQ", n, 0, ref.align(ref.HEADER + 8 * n))
    assert len(hdr) == ref.HEADER
    body = bytearray(hdr)
    for a, b in merges:
        body += struct.pack("<II", a, b)
    body += b"\0" * (ref.align(len(body)) - len(body))
    for kind, arr in tensors:
        body += b"\0" * (ref.align(len(body)) - len(body))
        if kind == "vec" or dtype == 0:
            body += arr.astype("<f4").tobytes()
        else:
            body += quantize_q8(arr)
    with open(path, "wb") as f:
        f.write(body)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    merges = train_bpe(TRAIN.encode(), N_MERGES)
    assert len(merges) == N_MERGES
    V, kv_dim = 256 + N_MERGES, KV * (DIM // HEADS)

    def M(r, c, s=0.25):
        return rng.normal(0, s, (r, c))

    def N_():
        return 1.0 + 0.1 * rng.normal(0, 1, DIM)

    tensors = [("mat", M(V, DIM, 0.5))]
    for _ in range(LAYERS):
        tensors += [("vec", N_()), ("mat", M(DIM, DIM)), ("mat", M(kv_dim, DIM)), ("mat", M(kv_dim, DIM)),
                    ("mat", M(DIM, DIM)), ("vec", N_()), ("mat", M(FFN, DIM)), ("mat", M(DIM, FFN)),
                    ("mat", M(FFN, DIM))]
    tensors += [("vec", N_()), ("mat", M(V, DIM, 0.5))]
    for name, dt in (("model_f32.ollm", 0), ("model_q8.ollm", 1)):
        write_model(os.path.join(OUT, name), dt, merges, tensors)

    models = {m: ref.load(os.path.join(OUT, f"model_{m}.ollm")) for m in ("f32", "q8")}
    cfg, mg, _ = models["f32"]
    assert mg == merges

    lines = []
    # ---- tokenizer fixtures ----
    def tok(group, data: bytes):
        ids = ref.encode(merges, data)
        assert ref.decode(merges, ids) == data
        lines.append("TOK\t%s\t%s\t%s" % (group, data.hex(), " ".join(map(str, ids))))

    for s in ["the quick brown fox", "offline inference", "attention mixes tokens", "hello world",
              "line one\r\nline two\r\n"]:
        tok("tok_1", s.encode())
    for b in [b"", b"\x00", b"\xff\xfe\x80", "café naïve".encode(), "日本語".encode(),
              "\U0001f600\U0001f600".encode(), b"\r\n", b"\r", b"\n\r\n\n", b"a\r\nb\nc\rd", b"\xed\xa0\x80 lone surrogate bytes"]:
        tok("tok_2", b)
    tok("tok_3", b"the " * 1000)
    tok("tok_3", b"a" * 4097)
    tok("tok_3", bytes(range(256)) * 4)
    for b in [b"line one\r\nline two\r\n", b"\r\n\r\n\r\n", b"x\ry\nz\r\n"]:
        tok("eol_1", b)

    # ---- numeric fixtures ----
    def num(group, mname, ids, gen_n):
        cfg_m, _, w = models[mname]
        lg = ref.prompt_logits(cfg_m, w, ids)
        n = min(gen_n, CTX - len(ids) + 1)
        g = ref.greedy(cfg_m, w, ids, n)
        lines.append("NUM\t%s\t%s\t%s\t%s\t%s" % (group, mname, " ".join(map(str, ids)), " ".join(map(str, g)),
                                                  " ".join(repr(float(x)) for x in lg)))

    prng = np.random.default_rng(SEED + 1)
    for mname, groups in (("f32", ("num_1", "num_2", "num_3")), ("q8", ("q_1",))):
        for _ in range(3):
            num(groups[0], mname, [int(x) for x in prng.integers(0, V, int(prng.integers(3, 12)))], 8)
        num(groups[0], mname, ref.encode(merges, b"the quick brown fox jumps"), 8)
        if mname == "f32":
            num("num_2", mname, [int(x) for x in prng.integers(0, V, CTX)], 8)       # full context
            num("num_2", mname, [int(x) for x in prng.integers(0, V, CTX - 1)], 8)   # one slot left
            num("num_3", mname, [0], 8)
            num("num_3", mname, [V - 1], 8)
            num("num_3", mname, [255, 0, V - 1], 8)
        else:
            num("q_1", mname, [int(x) for x in prng.integers(0, V, CTX)], 8)
            num("q_1", mname, [V - 1], 8)

    # ---- perplexity fixtures ----
    ptext = ("the quick brown fox jumps over the lazy dog; offline inference means no network.").encode()
    pids = ref.encode(merges, ptext)[:CTX]
    for mname in ("f32", "q8"):
        cfg_m, _, w = models[mname]
        lines.append("PPL\t%s\t%s\t%r" % (mname, " ".join(map(str, pids)), ref.ppl(cfg_m, w, pids)))
    with open(os.path.join(OUT, "ppl_text.txt"), "wb") as f:
        f.write(ptext)

    with open(os.path.join(OUT, "cases.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    man = []
    for n in ("model_f32.ollm", "model_q8.ollm", "cases.txt", "ppl_text.txt"):
        man.append("%s  %s" % (hashlib.sha256(open(os.path.join(OUT, n), "rb").read()).hexdigest(), n))
    with open(os.path.join(OUT, "MANIFEST.sha256"), "w", newline="\n") as f:
        f.write("\n".join(man) + "\n")
    print("\n".join(man))
    print("cases:", len(lines))


if __name__ == "__main__":
    main()
