#!/usr/bin/env python3
"""sandbox_run(cmd, os) -> {exit_code, sandbox, sandbox_verified, network_events[]}   (case net_1)

Runs a command with networking disabled and PROVES the sandbox blocks the network
by first attempting a connection inside it (must fail). Never skips silently:
if no sandbox can be established it exits 3 with "sandbox unavailable".

  Linux   : unshare -n (or -rn)         macOS : sandbox-exec (deny network*)
  Windows : no built-in per-process wrapper. Set OLLM_SANDBOX_ASSERT_NO_NETWORK=1 when the
            runner itself is a VM with no NIC / outbound-block firewall rule; the same
            connection self-check must still fail.
"""
import json
import os
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run  # noqa: E402

PROBE = ("import socket,sys\n"
         "s=socket.socket(); s.settimeout(2)\n"
         "try:\n"
         "    s.connect(('1.1.1.1',53)); sys.exit(0)\n"
         "except Exception:\n"
         "    sys.exit(7)\n")
NET_ERRORS = ("Network is unreachable", "Temporary failure in name resolution", "Could not resolve host",
              "Name or service not known", "Connection refused", "ENETUNREACH", "getaddrinfo failed")


def _wrappers():
    sysname = platform.system()
    if sysname == "Linux" and shutil.which("unshare"):
        return [("unshare -n", ["unshare", "-n"]), ("unshare -rn", ["unshare", "-rn"])]
    if sysname == "Darwin" and shutil.which("sandbox-exec"):
        return [("sandbox-exec", ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"])]
    if sysname == "Windows" and os.environ.get("OLLM_SANDBOX_ASSERT_NO_NETWORK") == "1":
        return [("external-no-nic (asserted)", [])]
    return []


def establish():
    for name, w in _wrappers():
        rc, _ = run(w + [sys.executable, "-I", "-c", PROBE], timeout=30)
        if rc == 7:          # connect failed inside the sandbox: it works
            return name, w
    return None, None


def sandbox_run(cmd, cwd=None, env=None, timeout=3600):
    name, w = establish()
    if name is None:
        return {"error": "sandbox unavailable; run in a container with --network none / a VM without a NIC",
                "exit_code": 3, "sandbox": None, "sandbox_verified": False, "network_events": []}
    rc, out = run(w + cmd, cwd=cwd, env=env, timeout=timeout)
    events = sorted({m for m in NET_ERRORS if m in out})
    return {"exit_code": rc, "sandbox": name, "sandbox_verified": True, "network_events": events,
            "output_tail": out[-1500:]}


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--":
        args = args[1:]
    res = sandbox_run(args)
    print(json.dumps(res, indent=1))
    sys.exit(res["exit_code"])
