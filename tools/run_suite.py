#!/usr/bin/env python3
"""Harness: build -> evaluate -> report (kernel v1.1, contract C2).

  python tools/run_suite.py --preset linux-gcc-release --asan-preset linux-clang-asan \
         --tsan-preset linux-clang-tsan --mode full --out reports/linux-gcc.json

Report: {"suite_version","platform","toolchain","gates":[...],"results":[{"case","platform","status","pass","evidence"}]}
Every matrix case appears exactly once; status is pass|fail|skip. A skip is never a pass,
and in --mode canary (or --strict) a skip is a failure. Exit code 0 only if nothing failed.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import matrix  # noqa: E402
import portability_lint  # noqa: E402
import repro_check  # noqa: E402
import sandbox_run  # noqa: E402
import xplat_compare  # noqa: E402
from common import SRC, build, find_exe, run, sha256  # noqa: E402

FIX = os.path.join(SRC, "fixtures")
MODEL = os.path.join(FIX, "model_f32.ollm")
X_PERF = 0.30  # perf gate: fail if tokens/s drops more than 30% below baseline
SAN_BAD = re.compile(r"ERROR: (Address|Thread|Leak)Sanitizer|runtime error:|WARNING: ThreadSanitizer|AddressSanitizer:DEADLYSIGNAL")


def res(case, status, evidence):
    return {"case": case, "status": status, "pass": status == "pass", "evidence": evidence}


def parse_cases(out):
    r = {}
    for line in out.splitlines():
        p = line.split("\t", 3)
        if len(p) >= 3 and p[0] == "CASE":
            r[p[1]] = res(p[1], p[2].lower(), p[3] if len(p) > 3 else "")
    return r


# ---- external graders ---------------------------------------------------------------
def grade_net_2():
    v = portability_lint.network(SRC)
    return res("net_2", "fail" if v else "pass",
               "static scan of build files + tools for fetch commands/URLs: %d violations %s" % (len(v), v[:3]))


def inner_net_build(preset, bdir, only):
    """Runs INSIDE the no-network sandbox: fresh configure + build + canary tests."""
    rc, log = build(preset, SRC, bdir)
    if rc:
        print(log[-2000:])
        return rc
    tests = find_exe(bdir, "ollm_tests")
    rc, out = run([tests, "--fixtures", FIX, "--only", only])
    print(out)
    return rc


def grade_net_1(preset, work, only):
    bdir = os.path.join(work, "net_build")
    r = sandbox_run.sandbox_run([sys.executable, "-I", os.path.abspath(__file__), "--inner-net-build", preset, bdir, only],
                                timeout=3000)
    if r.get("error"):
        return res("net_1", "fail", r["error"] + " (escalate: never skip)")
    ok = r["exit_code"] == 0 and not r["network_events"]
    return res("net_1", "pass" if ok else "fail",
               "clean configure+build+canary tests inside '%s' (connection probe blocked); exit=%d, network_events=%s%s" %
               (r["sandbox"], r["exit_code"], r["network_events"], "" if ok else " | " + r["output_tail"][-400:]))


def grade_rep(preset, work):
    r = repro_check.check(preset, os.path.join(work, "rep"))
    if "error" in r:
        return [res("rep_1", "fail", r["error"] + " " + r.get("log_tail", "")), res("rep_2", "fail", r["error"])]
    show = lambda d: ", ".join("%s=%s" % (k, v[:12]) for k, v in d.items())  # noqa: E731
    return [res("rep_1", "pass" if r["rep_1"] else "fail", "two clean builds, different build dirs: A[%s] B[%s]" % (show(r["sha_a"]), show(r["sha_b"]))),
            res("rep_2", "pass" if r["rep_2"] else "fail", "build from copied source tree at another path: A[%s] C[%s]" % (show(r["sha_a"]), show(r["sha_copy"])))]


def san_run(preset, work, name, args, env_extra=None):
    bdir = os.path.join(work, name)
    rc, log = build(preset, SRC, bdir)
    if rc:
        return None, "sanitizer build failed: " + log[-400:]
    env = {"ASAN_OPTIONS": "halt_on_error=1:detect_leaks=1:abort_on_error=0", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
           "TSAN_OPTIONS": "halt_on_error=1"}
    rc, out = run([find_exe(bdir, "ollm_tests"), "--fixtures", FIX] + args, env=env, timeout=3000)
    bad = SAN_BAD.search(out)
    cases = parse_cases(out)
    failed = [c for c, r in cases.items() if r["status"] == "fail"]
    return {"rc": rc, "reports": bool(bad), "cases": cases, "failed": failed, "tail": out[-600:]}, None


def grade_san(preset_asan, preset_tsan, work, fuzz, wanted):
    out = []
    if "san_1" in wanted or "san_2" in wanted:
        if not preset_asan:
            out += [res(c, "skip", "no ASan preset given for this platform (recorded gap)") for c in ("san_1", "san_2") if c in wanted]
        else:
            if "san_1" in wanted:
                r, err = san_run(preset_asan, work, "asan", ["--fuzz-iters", str(min(fuzz, 300))])
                if err:
                    out.append(res("san_1", "fail", err))
                else:
                    ok = r["rc"] == 0 and not r["reports"]
                    out.append(res("san_1", "pass" if ok else "fail",
                                   "full suite under %s: exit=%d, sanitizer reports=%s, %d cases run%s" % (preset_asan, r["rc"], r["reports"], len(r["cases"]), "" if ok else " | " + r["tail"][-300:])))
            if "san_2" in wanted:
                r, err = san_run(preset_asan, work, "asan", ["--only", "mdl_1,mdl_2,mdl_3,ctx_3", "--fuzz-iters", str(fuzz)])
                if err:
                    out.append(res("san_2", "fail", err))
                else:
                    ok = r["rc"] == 0 and not r["reports"]
                    out.append(res("san_2", "pass" if ok else "fail",
                                   "hostile-model cases + %d-mutant fuzz under %s: exit=%d, reports=%s" % (fuzz, preset_asan, r["rc"], r["reports"])))
    if "san_3" in wanted:
        if not preset_tsan:
            out.append(res("san_3", "skip", "no TSan preset for this platform (recorded gap: e.g. MSVC has no TSan)"))
        else:
            r, err = san_run(preset_tsan, work, "tsan", ["--only", "det_1,det_2,simd_2,map_2"])
            if err:
                out.append(res("san_3", "fail", err))
            else:
                ok = r["rc"] == 0 and not r["reports"]
                out.append(res("san_3", "pass" if ok else "fail",
                               "threaded cases under %s: exit=%d, reports=%s%s" % (preset_tsan, r["rc"], r["reports"], "" if ok else " | " + r["tail"][-300:])))
    return out


def grade_eol_2(ollm):
    samples = [b"a\r\nb\nc\rd", b"\r\n\r\n", b"line\n", b"ctrl-z \x1a here", b"\x00\x01\xff high bytes", "café \U0001f600".encode()]
    for s in samples:
        rc, out = run([ollm, "tokenize", MODEL, "--hex", s.hex()])
        if rc or "\r" in out or not out.endswith("\n") or out.count("\n") != 1:
            return res("eol_2", "fail", "tokenize stdout not LF-only for %r: %r" % (s, out[-80:]))
        ids = out.split()
        import subprocess
        p = subprocess.run([ollm, "detok", MODEL] + ids, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode or p.stdout != s:
            return res("eol_2", "fail", "detok bytes differ for %r: got %r" % (s, p.stdout))
    return res("eol_2", "pass", "%d byte strings (CR, LF, CRLF, Ctrl-Z, NUL, high bytes) round-trip exactly through the CLI; stdout is LF-only" % len(samples))


def grade_perf(ollm, key, work):
    import subprocess
    base_path = os.path.join(SRC, "baselines", key + ".json")
    base = json.load(open(base_path)) if os.path.exists(base_path) else {}
    out, changed = [], False
    for case, a in (("perf_1", ["--prompt", "8", "--gen", "24", "--reps", "400"]), ("perf_2", ["--prompt", "32", "--gen", "32", "--reps", "400"])):
        best = 0.0
        for _ in range(5):
            rc, o = run([ollm, "bench", MODEL, "-t", "1"] + a)
            if rc:
                best = -1
                break
            best = max(best, json.loads(o)["tok_per_s"])
        if best < 0:
            out.append(res(case, "fail", "bench failed"))
            continue
        if case not in base:
            base[case] = best
            changed = True
            out.append(res(case, "pass", "BASELINE RECORDED for %s: %.0f tok/s (first run on this platform; gate arms on the next run)" % (key, best)))
            continue
        delta = (best - base[case]) / base[case]
        out.append(res(case, "pass" if delta >= -X_PERF else "fail", "%.0f tok/s vs baseline %.0f (%+.1f%%, gate -%d%%)" % (best, base[case], delta * 100, X_PERF * 100)))
    if changed:
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        json.dump(base, open(base_path, "w"), indent=1)
    return out


def grade_xt(tests, key, work, other):
    mine = os.path.join(work, "xplat-%s.txt" % key)
    rc, o = run([tests, "--fixtures", FIX, "--emit-xplat", mine])
    if rc:
        return [res("xt_1", "fail", "emit failed: " + o[-200:]), res("xt_2", "fail", "emit failed")]
    shutil.copy(mine, os.path.join(SRC, "reports", "xplat-%s.txt" % key)) if os.path.isdir(os.path.join(SRC, "reports")) else None
    if not other:
        why = "needs another platform's xplat file (--xplat-other); this run wrote %s" % os.path.basename(mine)
        return [res("xt_1", "skip", why), res("xt_2", "skip", why)]
    r = xplat_compare.compare(xplat_compare.parse(mine), xplat_compare.parse(other))
    return [res(c, "pass" if r[c][0] else "fail", "%s | A=%s | B=%s" % (r[c][1], r["a"][:60], r["b"][:60])) for c in ("xt_1", "xt_2")]


# ---- main ---------------------------------------------------------------------------------
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--inner-net-build":
        sys.exit(inner_net_build(sys.argv[2], sys.argv[3], sys.argv[4]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--asan-preset")
    ap.add_argument("--tsan-preset")
    ap.add_argument("--mode", choices=["canary", "full"], default="full")
    ap.add_argument("--out")
    ap.add_argument("--xplat-other")
    ap.add_argument("--fuzz-iters", type=int, default=6000)
    ap.add_argument("--strict", action="store_true", help="treat skips as failures")
    ap.add_argument("--work")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="ollm_suite_")
    os.makedirs(work, exist_ok=True)
    wanted = matrix.CANARY if a.mode == "canary" else matrix.IDS
    strict = a.strict or a.mode == "canary"
    gates, results = [], {}

    # build_offline
    bdir = os.path.join(SRC, "build", a.preset)
    rc, log = build(a.preset, SRC, bdir)
    ollm, tests = find_exe(bdir, "ollm"), find_exe(bdir, "ollm_tests")
    gates.append({"gate": "build_offline", "preset": a.preset, "exit_code": rc, "binary_sha256": sha256(ollm) if ollm else None,
                  "warnings": len(re.findall(r"warning:", log))})
    if rc or not ollm or not tests:
        print(log[-3000:])
        print(json.dumps({"suite_version": common.SUITE_VERSION, "gates": gates, "error": "build failed"}, indent=1))
        sys.exit(1)
    info = common.platform_info(ollm)
    key = common.platform_key(info)
    gates.append({"gate": "platform_check", **info})
    for rules in ("portability", "net"):
        v = portability_lint.portability(SRC) if rules == "portability" else portability_lint.network(SRC)
        gates.append({"gate": "lint_" + rules, "pass": not v, "violations": v[:10]})
    rc, o = run([sys.executable, "-I", os.path.join(SRC, "tools", "check_fixtures.py")])
    gates.append({"gate": "fixtures_frozen", "pass": rc == 0, "detail": o.strip().split("\n")})

    # in-process cases
    t_ids = [m[0] for m in matrix.MATRIX if m[3] == "T" and m[0] in wanted]
    rc, out = run([tests, "--fixtures", FIX, "--only", ",".join(t_ids), "--fuzz-iters", "1500"], timeout=3000)
    results.update(parse_cases(out))
    for c in t_ids:
        results.setdefault(c, res(c, "fail", "test binary did not report this case (crash?) exit=%d tail=%r" % (rc, out[-200:])))

    # external graders
    if "net_1" in wanted:
        results["net_1"] = grade_net_1(a.preset, work, ",".join(c for c in matrix.CANARY if c in t_ids))
    if "net_2" in wanted:
        results["net_2"] = grade_net_2()
    if "rep_1" in wanted or "rep_2" in wanted:
        for r in grade_rep(a.preset, work):
            if r["case"] in wanted:
                results[r["case"]] = r
    for r in grade_san(a.asan_preset, a.tsan_preset, work, a.fuzz_iters, wanted):
        results[r["case"]] = r
    if "eol_2" in wanted:
        results["eol_2"] = grade_eol_2(ollm)
    if "perf_1" in wanted:
        for r in grade_perf(ollm, key, work):
            results[r["case"]] = r
    if "xt_1" in wanted:
        for r in grade_xt(tests, key, work, a.xplat_other):
            results[r["case"]] = r

    rows = []
    for c in wanted:
        r = results.get(c) or res(c, "fail", "no grader produced a result")
        r = dict(r, platform=key)
        if r["status"] == "skip" and strict:
            r["status"], r["pass"] = "fail", False
            r["evidence"] = "SKIP NOT ALLOWED in strict/canary mode: " + r["evidence"]
        rows.append(r)
    ids = [r["case"] for r in rows]
    assert sorted(ids) == sorted(wanted) and len(ids) == len(set(ids)), "matrix coverage violated"

    n = {s: sum(r["status"] == s for r in rows) for s in ("pass", "fail", "skip")}
    report = {"suite_version": common.SUITE_VERSION, "mode": a.mode, "platform": key, "toolchain": {**common.tool_versions(), "compiler": info.get("compiler"), "std_lib": info.get("std_lib")},
              "gates": gates, "summary": n, "results": rows}
    text = json.dumps(report, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w").write(text)
    for r in rows:
        print("%-7s %-5s %s" % (r["status"].upper(), r["case"], r["evidence"][:150]))
    print("\nplatform=%s  pass=%d fail=%d skip=%d  gates_ok=%s" % (key, n["pass"], n["fail"], n["skip"], all(g.get("pass", g.get("exit_code", 0) == 0) for g in gates if g["gate"] != "platform_check")))
    bad = n["fail"] or any(g.get("pass") is False for g in gates)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
