#!/usr/bin/env python3
"""Cross-platform parity (cases xt_1, xt_2).

Inputs are files written by `ollm_tests --emit-xplat`. Policy (kernel v1.1 mission):
  xt_1  tokenizer ids EXACTLY equal on every fixture
  xt_2  greedy tokens equal; logits within T_fp. Any divergence is reported with its
        first differing position and logit gap (then explained or re-baselined).
Bit-identical logits across OS/CPU are NOT required.
"""
import json
import sys

T_FP = 1e-4


def parse(path):
    d = {"meta": "", "TOK": {}, "LOGITS": {}, "GREEDY": {}}
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if not p:
            continue
        if p[0] == "META":
            d["meta"] = line.strip()
        elif p[0] == "TOK":
            d["TOK"][p[1]] = [int(x) for x in p[2:]]
        elif p[0] == "LOGITS":
            d["LOGITS"][p[1]] = [float(x) for x in p[2:]]
        elif p[0] == "GREEDY":
            d["GREEDY"][p[1]] = [int(x) for x in p[2:]]
    return d


def compare(a, b, tfp=T_FP):
    bad_tok = [k for k in a["TOK"] if a["TOK"].get(k) != b["TOK"].get(k)]
    xt1 = (not bad_tok and len(a["TOK"]) == len(b["TOK"]) and len(a["TOK"]) > 0,
           "%d tokenizer fixtures compared, %d mismatches %s" % (len(a["TOK"]), len(bad_tok), bad_tok[:5]))
    worst, div = 0.0, []
    for k in a["LOGITS"]:
        la, lb = a["LOGITS"][k], b["LOGITS"].get(k, [])
        if len(la) != len(lb):
            div.append({"case": k, "error": "logit length"})
            continue
        e = max(abs(x - y) for x, y in zip(la, lb))
        worst = max(worst, e)
        ga, gb = a["GREEDY"].get(k, []), b["GREEDY"].get(k, [])
        if ga != gb:
            pos = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), min(len(ga), len(gb)))
            div.append({"case": k, "first_diff_pos": pos, "max_logit_gap": e})
    ok = not div and worst <= tfp and len(a["LOGITS"]) > 0
    xt2 = (ok, "%d prompts: greedy identical=%s, max |logit diff|=%.3g (T_fp=%.1g)%s" %
           (len(a["LOGITS"]), not div, worst, tfp, (" divergences=%s" % json.dumps(div[:3])) if div else ""))
    return {"xt_1": xt1, "xt_2": xt2, "a": a["meta"], "b": b["meta"]}


if __name__ == "__main__":
    r = compare(parse(sys.argv[1]), parse(sys.argv[2]))
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["xt_1"][0] and r["xt_2"][0] else 1)
