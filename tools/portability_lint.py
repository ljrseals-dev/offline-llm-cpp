#!/usr/bin/env python3
# lint-exempt: this file defines the forbidden patterns it searches for.
"""portability_lint (invariant X4) and static network lint (invariant X1, case net_2).

usage: portability_lint.py [--rules portability|net|all] [--root DIR]
Prints JSON {"violations":[{"file","line","rule","text"}]}; exit 1 if any.
"""
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

OS_HEADERS = ["unistd.h", "windows.h", "sys/mman.h", "sys/stat.h", "sys/types.h", "fcntl.h", "pthread.h", "direct.h",
              "io.h", "shellapi.h", "dlfcn.h", "sys/time.h", "sys/resource.h", "winsock2.h", "sys/socket.h"]
INTRIN = re.compile(r"\b(_mm\d*_\w+|__m(?:128|256|512)\w*|vld1q_\w+|vaddq_\w+|vmulq_\w+|vmlaq_\w+|vaddvq_\w+|vdupq_\w+)\b")
INTRIN_HEADERS = ["immintrin.h", "emmintrin.h", "xmmintrin.h", "arm_neon.h", "intrin.h"]
OS_MACROS = re.compile(r"\b(_WIN32|_WIN64|__linux__|__APPLE__|__MACH__|__unix__|__unix|__ANDROID__|__FreeBSD__)\b")
PATH_JOIN = re.compile(r"""(\+\s*"[/\\]{1,2}")|("[/\\]{1,2}"\s*\+)""")
BAD_TYPES = re.compile(r"\b(long|wchar_t)\b")

NET_PATTERNS = [
    (re.compile(r"FetchContent|ExternalProject_Add|file\s*\(\s*DOWNLOAD|ExternalProject"), "net-cmake-fetch"),
    (re.compile(r"\bgit\s+(clone|submodule|fetch|pull)\b"), "net-git"),
    (re.compile(r"\b(curl|wget|Invoke-WebRequest|iwr)\b"), "net-downloader"),
    (re.compile(r"\bpip3?\s+install\b|\bnpm\s+(install|i)\b|\bconan\s+install\b|\bvcpkg\s+install\b"), "net-package-manager"),
    (re.compile(r"urllib\.request|\brequests\.|http\.client|socket\.create_connection|urlopen"), "net-python-http"),
    (re.compile(r"https?://[^\s\"']+"), "net-url"),
]


def strip_cpp(src, keep_strings):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in src[i:j]))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(src[i:j] if keep_strings else '""')
            i = j
        elif c == "'":
            j = i + 1
            while j < n and src[j] != "'":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append("''")
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def rel(p, root):
    return os.path.relpath(p, root).replace(os.sep, "/")


def walk(root, dirs, exts):
    for d in dirs:
        base = os.path.join(root, d)
        for dp, dn, fn in os.walk(base):
            dn[:] = [x for x in dn if x not in ("build", ".git")]
            for f in fn:
                if f.endswith(exts):
                    yield os.path.join(dp, f)


def portability(root):
    v = []

    def add(f, line, rule, text=""):
        v.append({"file": rel(f, root), "line": line, "rule": rule, "text": text.strip()[:100]})

    for f in walk(root, ["src", "include", "tests"], (".h", ".hpp", ".cpp", ".c")):
        r = rel(f, root)
        in_platform = r.startswith("src/platform/")
        is_kernel_simd = r in ("src/core/kernels_avx2.cpp", "src/core/kernels_neon.cpp")
        is_public_hdr = r == "include/ollm/ollm.h"
        lib_code = r.startswith(("src/core/", "src/api/", "include/"))
        raw = open(f, encoding="utf-8").read()
        code = strip_cpp(raw, keep_strings=False)
        code_s = strip_cpp(raw, keep_strings=True)
        lines, lines_s = code.split("\n"), code_s.split("\n")
        for no, ln in enumerate(lines, 1):
            m = re.match(r"\s*#\s*include\s*[<\"]([^>\"]+)[>\"]", raw.split("\n")[no - 1])
            if m:
                h = m.group(1)
                if h in OS_HEADERS and not in_platform:
                    add(f, no, "os-header-outside-platform", h)
                if h in INTRIN_HEADERS and not (is_kernel_simd or in_platform):
                    add(f, no, "intrinsics-header-outside-kernels", h)
            if INTRIN.search(ln) and not is_kernel_simd:
                add(f, no, "intrinsic-outside-kernel-file", ln)
            if OS_MACROS.search(ln) and not in_platform and not is_public_hdr:
                add(f, no, "os-ifdef-outside-platform", ln)
            if (r.startswith("src/") and not in_platform) or is_public_hdr:
                if PATH_JOIN.search(lines_s[no - 1]):
                    add(f, no, "raw-path-join", lines_s[no - 1])
            if lib_code and BAD_TYPES.search(ln):
                add(f, no, "non-fixed-width-type", ln)
        if is_kernel_simd and not re.search(r"#\s*if\s+defined\(OLLM_HAVE_", raw):
            add(f, 1, "unguarded-intrinsics-file")
    # CMake: non-portable flags must be conditional (lint: bare -m flags / -march at top level)
    cm = os.path.join(root, "CMakeLists.txt")
    if os.path.exists(cm):
        cl = open(cm, encoding="utf-8").read().split("\n")
        for no, ln in enumerate(cl, 1):
            if re.search(r"-march=native|-mavx|-mfma", ln):
                ctx = " ".join(cl[max(0, no - 3):no])  # allowed only as a per-source property for the SIMD file
                if not ("set_source_files_properties" in ctx and "kernels_avx2.cpp" in ctx):
                    add(cm, no, "nonportable-flag-in-shared-cmake", ln)
    return v


def network(root):
    v = []
    targets = [os.path.join(root, "CMakeLists.txt"), os.path.join(root, "CMakePresets.json")]
    targets += list(walk(root, ["cmake", ".github"], (".cmake", ".txt", ".yml", ".yaml", ".json")))
    targets += [p for p in walk(root, ["tools"], (".py", ".sh", ".ps1", ".cmake")) if os.path.basename(p) != "portability_lint.py"]
    if os.path.exists(os.path.join(root, ".gitmodules")):
        v.append({"file": ".gitmodules", "line": 1, "rule": "net-git-submodules", "text": ""})
    for f in targets:
        if not os.path.exists(f):
            continue
        for no, ln in enumerate(open(f, encoding="utf-8").read().split("\n"), 1):
            s = ln.strip()
            if s.startswith("#") or s.startswith("//"):
                continue
            for pat, rule in NET_PATTERNS:
                if pat.search(ln):
                    v.append({"file": rel(f, root), "line": no, "rule": rule, "text": s[:100]})
    return v


def main():
    rules, root = "all", ROOT
    a = sys.argv[1:]
    while a:
        k = a.pop(0)
        if k == "--rules":
            rules = a.pop(0)
        elif k == "--root":
            root = os.path.abspath(a.pop(0))
    viol = []
    if rules in ("portability", "all"):
        viol += portability(root)
    if rules in ("net", "all"):
        viol += network(root)
    print(json.dumps({"rules": rules, "violations": viol}, indent=1))
    return 1 if viol else 0


if __name__ == "__main__":
    sys.exit(main())
