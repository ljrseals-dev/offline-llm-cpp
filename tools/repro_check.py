#!/usr/bin/env python3
"""repro_check(preset) -> {sha_a, sha_b, equal}   (cases rep_1, rep_2)

rep_1: two clean builds of the same source in DIFFERENT build dirs.
rep_2: a build from a byte-identical COPY of the source tree in a different path.
Pass = identical SHA-256 for the CLI binary and the shared library.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SRC, build, find_exe, run, sha256, shared_lib  # noqa: E402


def artifacts(bdir):
    out = {}
    exe = find_exe(bdir, "ollm")
    lib = shared_lib(bdir)
    if exe:
        out["ollm"] = sha256(exe)
    if lib:
        out[os.path.basename(lib)] = sha256(lib)
    return out


def copy_tree(dst):
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "reports"))


def check(preset, work):
    a, b, c = (os.path.join(work, n) for n in ("build_a", "build_with_a_much_longer_name_b", "x"))
    results = {"preset": preset}
    rc, log = build(preset, SRC, a)
    if rc:
        return {"error": "build a failed", "log_tail": log[-800:]}
    rc, log = build(preset, SRC, b)
    if rc:
        return {"error": "build b failed", "log_tail": log[-800:]}
    copy = os.path.join(work, "copy_of_source_tree")
    copy_tree(copy)
    rc, log = build(preset, copy, c)
    if rc:
        return {"error": "build c failed", "log_tail": log[-800:]}
    A, B, C = artifacts(a), artifacts(b), artifacts(c)
    results.update(sha_a=A, sha_b=B, sha_copy=C, rep_1=A == B and bool(A), rep_2=A == C and bool(A))
    return results


if __name__ == "__main__":
    preset = sys.argv[1]
    work = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="ollm_rep_")
    os.makedirs(work, exist_ok=True)
    r = check(preset, work)
    print(json.dumps(r, indent=1))
    sys.exit(0 if r.get("rep_1") and r.get("rep_2") else 1)
