#!/usr/bin/env python3
"""Independent float64 reference for the OLLM format (loader + BPE + forward pass).

Shares no code with the C++ engine. Used to generate frozen fixtures and to
re-verify them. Requires numpy (generation time only, never build/run time).
"""
import math
import struct

import numpy as np

ALIGN = 32
HEADER = 64


def align(n, a=ALIGN):
    return (n + a - 1) // a * a


def load(path):
    buf = open(path, "rb").read()
    assert buf[:4] == b"OLLM"
    (ver, dtype, vocab, dim, n_layers, n_heads, n_kv, ffn, n_ctx) = struct.unpack_from("<9I", buf, 4)
    theta, eps = struct.unpack_from("<2f", buf, 40)
    n_merges, reserved, data_off = struct.unpack_from("<IIQ", buf, 48)
    assert ver == 1 and vocab == 256 + n_merges and reserved == 0
    assert data_off == align(HEADER + 8 * n_merges)
    merges = [struct.unpack_from("<II", buf, HEADER + 8 * i) for i in range(n_merges)]
    cfg = dict(dtype=dtype, vocab=vocab, dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv=n_kv,
               ffn=ffn, n_ctx=n_ctx, theta=float(theta), eps=float(eps), hd=dim // n_heads)
    cur = [data_off]

    def take(nbytes):
        start = align(cur[0])
        cur[0] = start + nbytes
        return start

    def vec(n):
        s = take(4 * n)
        return np.frombuffer(buf, dtype="<f4", count=n, offset=s).astype(np.float64)

    def mat(rows, cols):
        if dtype == 0:
            s = take(4 * rows * cols)
            return np.frombuffer(buf, dtype="<f4", count=rows * cols, offset=s).astype(np.float64).reshape(rows, cols)
        nb = cols // 32
        s = take(rows * nb * 36)
        raw = np.frombuffer(buf, dtype=np.uint8, count=rows * nb * 36, offset=s).reshape(rows, nb, 36)
        scale = np.ascontiguousarray(raw[:, :, :4]).view("<f4").reshape(rows, nb).astype(np.float64)
        q = raw[:, :, 4:].view(np.int8).astype(np.float64)
        return (q * scale[:, :, None]).reshape(rows, cols)

    kv_dim = n_kv * cfg["hd"]
    w = dict(tok_emb=mat(vocab, dim), layers=[])
    for _ in range(n_layers):
        w["layers"].append(dict(attn_norm=vec(dim), wq=mat(dim, dim), wk=mat(kv_dim, dim), wv=mat(kv_dim, dim),
                                wo=mat(dim, dim), ffn_norm=vec(dim), w1=mat(ffn, dim), w2=mat(dim, ffn), w3=mat(ffn, dim)))
    w["final_norm"] = vec(dim)
    w["output"] = mat(vocab, dim)
    assert cur[0] == len(buf), (cur[0], len(buf))
    return cfg, merges, w


# ---- BPE (written independently of the C++ implementation) ----------------------
def encode(merges, data: bytes):
    rank = {(a, b): i for i, (a, b) in enumerate(merges)}
    ids = list(data)
    while len(ids) >= 2:
        best = None
        for i in range(len(ids) - 1):
            r = rank.get((ids[i], ids[i + 1]))
            if r is not None and (best is None or r < best):
                best = r
        if best is None:
            break
        a, b = merges[best]
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                out.append(256 + best)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def decode(merges, ids):
    exp = {i: bytes([i]) for i in range(256)}
    for i, (a, b) in enumerate(merges):
        exp[256 + i] = exp[a] + exp[b]
    return b"".join(exp[i] for i in ids)


# ---- forward pass -----------------------------------------------------------------
def rmsnorm(x, w, eps):
    return x / math.sqrt(float(np.mean(x * x)) + eps) * w


def rope(v, heads, hd, pos, theta):
    v = v.reshape(heads, hd // 2, 2).copy()
    for i in range(hd // 2):
        ang = pos * theta ** (-2.0 * i / hd)
        c, s = math.cos(ang), math.sin(ang)
        a, b = v[:, i, 0].copy(), v[:, i, 1].copy()
        v[:, i, 0] = a * c - b * s
        v[:, i, 1] = a * s + b * c
    return v.reshape(-1)


class Session:
    def __init__(self, cfg, w):
        self.cfg, self.w, self.pos = cfg, w, 0
        self.k = [[] for _ in range(cfg["n_layers"])]
        self.v = [[] for _ in range(cfg["n_layers"])]

    def step(self, token):
        c, w = self.cfg, self.w
        assert self.pos < c["n_ctx"]
        hd, group = c["hd"], c["n_heads"] // c["n_kv"]
        x = w["tok_emb"][token].copy()
        for l, L in enumerate(w["layers"]):
            xb = rmsnorm(x, L["attn_norm"], c["eps"])
            q = rope(L["wq"] @ xb, c["n_heads"], hd, self.pos, c["theta"])
            k = rope(L["wk"] @ xb, c["n_kv"], hd, self.pos, c["theta"])
            v = L["wv"] @ xb
            self.k[l].append(k)
            self.v[l].append(v)
            K, V = np.array(self.k[l]), np.array(self.v[l])
            ao = np.zeros(c["dim"])
            for h in range(c["n_heads"]):
                kvh = h // group
                qh = q[h * hd:(h + 1) * hd]
                sc = K[:, kvh * hd:(kvh + 1) * hd] @ qh / math.sqrt(hd)
                p = np.exp(sc - sc.max())
                p /= p.sum()
                ao[h * hd:(h + 1) * hd] = p @ V[:, kvh * hd:(kvh + 1) * hd]
            x = x + L["wo"] @ ao
            xb = rmsnorm(x, L["ffn_norm"], c["eps"])
            h1, h3 = L["w1"] @ xb, L["w3"] @ xb
            x = x + L["w2"] @ ((h1 / (1.0 + np.exp(-h1))) * h3)
        self.pos += 1
        return w["output"] @ rmsnorm(x, w["final_norm"], c["eps"])


def prompt_logits(cfg, w, ids):
    s = Session(cfg, w)
    out = None
    for t in ids:
        out = s.step(t)
    return out


def greedy(cfg, w, ids, n, min_margin=1e-3):
    """First token = argmax after the prompt; later tokens fed back while ctx allows."""
    s = Session(cfg, w)
    out = None
    for t in ids:
        out = s.step(t)
    gen = []
    for g in range(n):
        top2 = np.partition(out, -2)[-2:]
        assert top2[1] - top2[0] >= min_margin, f"near-tie at gen step {g}: {top2}"
        nxt = int(np.argmax(out))
        gen.append(nxt)
        if g + 1 < n:
            out = s.step(nxt)
    return gen


def ppl(cfg, w, ids):
    s = Session(cfg, w)
    nll = 0.0
    for i in range(len(ids) - 1):
        lg = s.step(ids[i])
        m = lg.max()
        lse = m + math.log(float(np.exp(lg - m).sum()))
        nll += lse - lg[ids[i + 1]]
    return math.exp(nll / (len(ids) - 1))
