"""Shared helpers for the harness. Standard library only; works on Linux, macOS, Windows."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXE = ".exe" if os.name == "nt" else ""
SUITE_VERSION = "offline-llm-cpp-v1.1"


def run(cmd, cwd=None, env=None, timeout=1800, capture=True):
    e = dict(os.environ)
    e.setdefault("SOURCE_DATE_EPOCH", "1700000000")
    e["ZERO_AR_DATE"] = "1"
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=cwd, env=e, timeout=timeout, stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.STDOUT if capture else None)
    out = p.stdout.decode("utf-8", "replace") if capture and p.stdout is not None else ""
    return p.returncode, out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jobs():
    return str(max(1, (os.cpu_count() or 2) - 1))


def build(preset, src, bdir, extra=()):
    """Configure + build `preset` from `src` into `bdir`. Returns (exit_code, log)."""
    env = {"CMAKE_BUILD_PARALLEL_LEVEL": jobs()}
    rc, out1 = run(["cmake", "--preset", preset, "-S", src, "-B", bdir] + list(extra), cwd=src, env=env)
    if rc != 0:
        return rc, out1
    rc, out2 = run(["cmake", "--build", bdir, "--config", "Release"], cwd=src, env=env)
    return rc, out1 + out2


def find_exe(bdir, name):
    for sub in ("", "Release", "RelWithDebInfo"):
        p = os.path.join(bdir, sub, name + EXE)
        if os.path.exists(p):
            return p
    return None


def shared_lib(bdir):
    names = ["libollm.so", "libollm.dylib", "ollm.dll"]
    for sub in ("", "Release", "RelWithDebInfo"):
        for n in names:
            p = os.path.join(bdir, sub, n)
            if os.path.exists(p):
                return p
    return None


def platform_info(ollm_exe):
    rc, out = run([ollm_exe, "platform"])
    try:
        return json.loads(out)
    except Exception:
        return {"os": platform.system().lower(), "arch": platform.machine().lower(), "compiler": "unknown"}


def platform_key(info):
    comp = str(info.get("compiler", "unknown")).lower()
    name, _, ver = comp.partition("-")
    return "%s-%s-%s%s" % (info.get("os"), info.get("arch"), name, ver.split(".")[0] if ver else "")


def tool_versions():
    v = {"python": sys.version.split()[0]}
    for name, cmd in (("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"])):
        try:
            rc, out = run(cmd)
            v[name] = out.strip().split("\n")[0]
        except Exception:
            v[name] = "missing"
    return v
