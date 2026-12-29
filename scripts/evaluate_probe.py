"""Final evaluation of the frozen probe. Usage: python scripts/evaluate_probe.py 1   (1 = k of the frozen setup). MATH-500 without threshold; OOD threshold calibrated on 3 unlabeled questions.
Correctness = the original training-label check. CPU only, overwrites nothing. (Name in the frozen protocol: eval_sweep_n3.py)"""
import ast, glob, json, math, os, random, re, sys
from functools import lru_cache
from operator import mul
from typing import Any, Dict, List, Optional, Tuple
from math_verify import parse, verify

ns = {"re": re, "Any": Any, "Optional": Optional, "List": List, "Dict": Dict, "Tuple": Tuple, "parse": parse, "verify": verify}
for f, names in (("utils.py", ["_extract_boxed_answer_at", "extract_boxed_answer"]),
                 ("vllm_sentence_causal.py", ["_normalize_answer_text", "_normalize_mcq_answer", "_extract_answer_from_continuation", "_math_parse_variants", "_math_verify_with_variants", "_verify_answer_equivalence"]),
                 ("solution_probe_early_exit_exps.py", ["_passes_class2_gate", "_first_class2_run"])):
    src = open("attributions/" + f).read(); defs = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    for n in names: exec(defs[n], ns)
extract = lambda g: ns["_extract_answer_from_continuation"](r"Therefore, the final answer is \boxed{", g or "")
same = lru_cache(None)(lambda ref, ans, dom: bool(ns["_verify_answer_equivalence"](ref, ans, dom)["equivalent"]))

B = os.environ.get("AUDIT_ROOT", "/share/ai-lab/scandussio"); S = "contribution_graphs/sentence_causal/boxed"; R = f"{B}/neurohike_outputs_new"
SWEEP = f"math-500/{S}/solution_probe_sweeps/safety_window_v2"; MAIN_K = int(sys.argv[1]); OUT = f"{B}/early_exit_final_sweep_k{MAIN_K}_nomiss_n3.json"
assert not os.path.exists(OUT), OUT + " already exists"
DATASETS = ["MATH-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]
MODELS = ["gpt-oss-20b", "gemma-4-26B-A4B-it", "Qwen3-14B", "Phi-4-reasoning-plus"]
KS, SHOW, FIXED = (1, 2, 5), (0.0, .5, .6, .7, .8, .9), (10, 20, 30, 40, 50, 60, 70, 80, 90, 95)
GRID = [0.0] + [round(.5 + .025 * i, 3) for i in range(19)] + [.97, .98, .99, 1.01]   # 0 = argmax only, 1.01 = never exit
N_CAL, EPS, DRAWS = 3, .05, 1000; OTHER = [k for k in KS if k != MAIN_K]

def run_dir(m, d):
    if m.startswith("Phi"): return f"{R}/{m}/{SWEEP}/layer50_last128/early_exit_paper_{'math-500' if d == 'MATH-500' else d}"
    if m.startswith("gemma") and d == "MATH-500": return f"{R}/{m}/{SWEEP}/layer100_last64/early_exit_paper_math-500_merged"
    return glob.glob(f"{B}/daniel_early_exit/{m}/MATH-500/{S}/*/early_exit_{d}_main_grid")[0]

def attr_dir(m, d):
    c = [x for x in glob.glob(f"{R}/{m}/*") if os.path.basename(x).lower() == d.lower()]
    return max(c, key=lambda x: len(glob.glob(f"{x}/{S}/question_*.json"))) + f"/{S}"

def load(m, d):   # per question: list of traces; a trace maps every exit rule to (CoT used, correct, answer changed, boundary outcome)
    Q = []
    for f in sorted(glob.glob(run_dir(m, d) + "/early_exit_q*.json")):
        q = json.load(open(f)); gt = str(q["GT_answer"]); af = f"{attr_dir(m, d)}/question_{int(re.findall(r'[0-9]+', os.path.basename(f))[-1]):04d}.json"
        if not os.path.exists(af): continue
        A, T = {t["trace_index"]: t for t in json.load(open(af))["traces"] if not t.get("skipped")}, []
        for t in q["traces"]:
            E, s, a = t.get("experiments") or {}, t.get("scored_sentences") or [], A.get(t["trace_index"])
            if not s or a is None or "baseline_fixed_p50" not in E: continue
            g, sp = a["semantic_guess_labels"], a["sentence_spans"]; dom = g["answer_domain"]; full = str(g["full_cot_extracted_answer"] or "")
            ref = E["baseline_fixed_p50"]; tot = ref["n_cot_tokens_total"]; pos = {x["sentence_index"]: x["end_pos"] for x in s}; shift = ref["n_cot_tokens_kept"] - pos[ref["exit_sentence_idx"]]
            cb = next((i for i, x in enumerate(s) if x["label"] == 2), None)
            def leave(i):
                o = None if cb is None else ("miss", 0) if i is None else ("early", 0) if i < cb else ("detect", (i - cb) / len(s))
                if i is None: return 1.0, same(gt, full, dom), 0, o, 1
                j = s[i]["sentence_index"]; ans = str(sp[j]["semantic_guess"]["extracted_answer"] or "")
                return min(tot, pos[j] + shift) / tot, same(gt, ans, dom), int(not same(full, ans, dom)), o, 0
            r = {"full": leave(None), "no_cot": (1 - E["baseline_nocot"]["saved_fraction"], same(gt, extract(a.get("no_cot_response")), dom), 0, None)}
            for p in FIXED: r[f"fixed_{p}"] = leave(max(1, math.ceil(len(s) * p / 100)) - 1)
            for k in KS:
                for th in GRID: r[k, th] = leave(ns["_first_class2_run"](s, k, class2_prob_threshold=th or None))
            T.append(r)
        if T: Q.append(T)
    return Q

def interp(P, x):   # accuracy of a curve at a given CoT; None outside it
    P = sorted(P)
    return next((y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1e-12) for (x0, y0), (x1, y1) in zip(P, P[1:]) if x0 <= x <= x1), None)

CAP = []
def pick(changed, never, qs):   # from the strictest threshold down, stop before the average share of changed answers exceeds EPS
    best = GRID[-1]
    for th in reversed(GRID):
        if sum(changed[th][q] for q in qs) / len(qs) > EPS: break
        best = th
    miss, wrong = ({t: sum(v[t][q] for q in qs) / len(qs) for t in GRID} for v in (never, changed))
    ok = [t for t in GRID if miss[t] <= miss[0.0]]   # thresholds that never miss more than no threshold
    CAP.append(best not in ok)
    return best if best in ok else min(ok, key=lambda t: (wrong[t], t))   # otherwise fewest changed answers, then lowest threshold

mean = lambda v: sum(v) / len(v)
def ci(v): v = sorted(v); return [v[int(.025 * (len(v) - 1))], v[math.ceil(.975 * (len(v) - 1))]]
name = lambda th: "none" if th == 0 else "never" if th > 1 else f"{th:.2f}".rstrip("0")
ref, res, verdict, bad = json.load(open(f"{B}/early_exit_all_thresholds_v2.json")), {}, {k: [] for k in OTHER}, 0
for m in MODELS:
    res[m] = {}
    for d in DATASETS:
        Q = load(m, d); nq, keys = len(Q), list(Q[0][0]); N = [len(T) for T in Q]
        X = {k: [sum(t[k][0] for t in T) for T in Q] for k in keys}; Y = {k: [sum(t[k][1] for t in T) for T in Q] for k in keys}
        changed = {th: [mean([t[MAIN_K, th][2] for t in T]) for T in Q] for th in GRID}
        never = {th: [mean([t[MAIN_K, th][4] for t in T]) for T in Q] for th in GRID}; CAP.clear()
        def points(w):   # every exit rule on questions weighted by w
            n = sum(map(mul, w, N)); return {k: (sum(map(mul, w, X[k])) / n, sum(map(mul, w, Y[k])) / n) for k in keys}
        fixed = lambda P, x: interp([P["no_cot"], P["full"]] + [P[f"fixed_{p}"] for p in FIXED], x)
        curve = lambda P, k: [P[k, th] for th in GRID]
        def versus(P, k):   # accuracy of this k minus k=2 at the same CoT used, averaged over the k=2 points it can reach
            v = [y - P[MAIN_K, th][1] for th in SHOW if (y := interp(curve(P, k), P[MAIN_K, th][0])) is not None]; return mean(v) if v else None
        P0, rng = points([1] * nq), random.Random(0); boot, cal, held = {}, {}, []; ths, reach = [], {k: sum(interp(curve(P0, k), P0[MAIN_K, th][0]) is not None for th in SHOW) for k in OTHER}
        for k_ in KS:   # must reproduce the numbers already checked by the audit
            for th in (0.0, .7, .8, .9):
                o = ref[m][d]["points"].get(f"k{k_}_{'none' if not th else th}"); bad += o is not None and max(abs(a - b) for a, b in zip(o, P0[k_, th])) > 1e-6
        def table1(th, qs):   # boundary metrics at k=2 (exact: k=1) on the traces of questions qs that have a boundary
            o = [t for q in qs for t in Q[q] if t["full"][3] is not None]; v = [t[MAIN_K, th] for t in o]; h = sorted(x[3][1] for x in v if x[3][0] == "detect")
            return [mean([x[3][0] == c for x in v]) for c in ("detect", "early", "miss")] + [mean([t[1, th][3] == ("detect", 0.0) for t in o]), h[len(h) // 2] if h else 1.0, mean([1 - x[0] for x in v])]
        for _ in range(DRAWS):
            w = [0] * nq
            for i in rng.choices(range(nq), k=nq): w[i] += 1
            P = points(w)
            for k in KS:
                for th in SHOW:
                    boot.setdefault(("acc", k, th), []).append(P[k, th][1]); f = fixed(P, P[k, th][0])
                    if f is not None: boot.setdefault(("gain", k, th), []).append(P[k, th][1] - f)
            for k in OTHER:
                v = versus(P, k)
                if v is not None: boot.setdefault(("k", k), []).append(v)
            if d != "MATH-500" and nq > N_CAL + 4:   # draw calibration questions, bootstrap the remaining ones
                c = rng.sample(range(nq), N_CAL); th = pick(changed, never, c); rest = [i for i in range(nq) if i not in c]; ths.append(th); held.append(table1(th, rest))
                one = points([int(i in rest) for i in range(nq)]); w = [0] * nq
                for i in rng.choices(rest, k=len(rest)): w[i] += 1
                P = points(w)
                for k in KS:
                    e, f, g = cal.setdefault(k, ([], [], [])); a, b = one[k, th], P[k, th]
                    e.append((a[0], a[1], one["full"][1] - a[1], a[1] - (fixed(one, a[0]) if fixed(one, a[0]) is not None else a[1]))); f.append((b[0], b[1], P["full"][1] - b[1], b[1] - (fixed(P, b[0]) if fixed(P, b[0]) is not None else b[1])))
        R0 = {"questions": nq, "traces": sum(N), "full": P0["full"], "no_cot": P0["no_cot"], "fixed": {p: P0[f"fixed_{p}"] for p in FIXED}, "sweep": {}, "table1": {}, "same_cot_vs_main": {}}
        print(f"\n=== {m} | {d} | {nq} questions, {sum(N)} traces | full CoT {P0['full'][1]:.2f}, no CoT {P0['no_cot'][1]:.2f}")
        print(f"  {'p >=':<7}" + "".join(f"{f'k={k}: accuracy [95% CI] @CoT (vs fixed)':>44}" for k in KS))
        for th in SHOW:
            row = f"  {name(th):<7}"
            for k in KS:
                x, y = P0[k, th]; a = ci(boot["acc", k, th]); f = fixed(P0, x); G = boot.get(("gain", k, th)); g = None if f is None or not G else [y - f] + ci(G)
                R0["sweep"][f"k{k}_{name(th)}"] = {"cot": x, "acc": y, "acc_ci": a, "gain_vs_fixed": g}
                row += f"{f'{y:.2f} [{a[0]:.2f}-{a[1]:.2f}] @{x:.2f} (' + ('n/a' if g is None else f'{100 * g[0]:+.0f}' + ('*' if g[1] > 0 or g[2] < 0 else '')) + ')':>44}"
            print(row)
        for k in KS:
            if k in cal:
                e, f, _ = cal[k]; t = sorted(ths); v = [mean([x[i] for x in e]) for i in range(4)]; c = [ci([x[i] for x in f]) for i in range(4)]
                R0.setdefault("calibrated", {})[f"k{k}"] = {"threshold": [t[len(t) // 10], t[len(t) // 2], t[9 * len(t) // 10]], "cot": v[0], "acc": v[1], "acc_ci": c[1], "loss": v[2], "loss_ci": c[2], "gain_vs_fixed": [v[3]] + c[3]}
                print(f"  calibrated, k={k}{' (main)' if k == MAIN_K else '':<7} p = {name(t[len(t) // 2])} [{name(t[len(t) // 10])}-{name(t[9 * len(t) // 10])}]: accuracy {v[1]:.2f} [{c[1][0]:.2f}-{c[1][1]:.2f}] @{v[0]:.2f}, points lost {100 * v[2]:.0f} [{100 * c[2][0]:.0f},{100 * c[2][1]:.0f}], vs fixed {100 * v[3]:+.0f} [{100 * c[3][0]:.0f},{100 * c[3][1]:.0f}]")
        NAMES = ("det", "early", "miss", "exact", "delay", "saved"); z = table1(0.0, range(nq)); R0["table1"]["no threshold"] = dict(zip(NAMES, z))
        print(f"  Table 1, k={MAIN_K}, no threshold            " + "  ".join(f"{n} {x:.0%}" for n, x in zip(NAMES, z)))
        if CAP: print(f"  no-miss rule changed p in {mean(CAP):.0%} of the draws"); R0["nomiss_applied"] = mean(CAP)
        if held:   # every draw is scored only on the questions not used to calibrate it
            z = [mean([h[i] for h in held]) for i in range(6)]; c = [ci([h[i] for h in held]) for i in range(6)]; R0["table1"]["calibrated, held-out"] = {n: [x] + y for n, x, y in zip(NAMES, z, c)}
            print(f"  Table 1, k={MAIN_K}, calibrated, held-out    " + "  ".join(f"{n} {x:.0%} [{y[0]:.0%}-{y[1]:.0%}]" for n, x, y in zip(NAMES, z, c)))
        elif d != "MATH-500": print(f"  not calibrated: only {nq} questions")
        for k in OTHER:
            v = versus(P0, k)
            if v is None: print(f"  k={k} vs k={MAIN_K}: no common CoT range"); continue
            c = ci(boot["k", k]); w = "better" if c[0] > 0 else "worse" if c[1] < 0 else "no difference"; verdict[k].append((d, w, v)); R0["same_cot_vs_main"][k] = {"diff": v, "ci": c, "points_compared": reach[k]}
            print(f"  k={k} vs k={MAIN_K} at the same CoT: {100 * v:+.1f} points [{100 * c[0]:+.1f},{100 * c[1]:+.1f}] -> {w} ({reach[k]}/{len(SHOW)} thresholds comparable)", flush=True)
        res[m][d] = R0
print("\n=== is k=2 a reasonable choice? (same CoT used, 95% CI)")
for k in OTHER:
    for lab, sel in (("MATH-500", lambda d: d == "MATH-500"), ("OOD", lambda d: d != "MATH-500")):
        v = [x for x in verdict[k] if sel(x[0])]
        if v: print(f"  k={k} vs k={MAIN_K} on {lab:<9}" + ", ".join(f"{w} {sum(x[1] == w for x in v)}/{len(v)}" for w in ("better", "no difference", "worse")) + f", mean {100 * mean([x[2] for x in v]):+.1f} points")
json.dump(res, open(OUT, "w"), indent=1)
print(f"\n* = 95% CI excludes 0. Points different from early_exit_all_thresholds_v2: {bad} (must be 0)\nsaved {OUT}")
