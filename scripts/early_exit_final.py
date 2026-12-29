# final numbers of the paper: probes of the sweep, k = 1, p = .5 on MATH-500, elsewhere p from 3 questions going UP from .5 (first p that changes at most 5% of the answers).
# Learn-to-Stop: same rule, same questions, also on MATH-500. Everything on the same traces. Writes results, Table 1 and every number as LaTeX commands in one new folder
import math, random, sys; sys.path.insert(0, "scripts/baselines")
from common import *
import learn_to_stop as l2s
NO_MISS = "no-miss" in sys.argv; OUTDIR = f"{B}/final_results" + ("_nomiss" if NO_MISS else ""); P_MATH, EPS, DRAWS, FIXED = .5, .05, 1000, (10, 20, 30, 40, 50, 70, 80, 90, 95)
P = [round(.5 + .025 * i, 3) for i in range(19)] + [.97, .98, .99, 1.01]; mean = lambda v: sum(v) / len(v) if len(v) else float("nan"); L = [x for x in l2s.GRID]
ns = {"re": re, "Any": Any, "Optional": Optional, "List": List, "Dict": Dict, "Tuple": Tuple}
for f, names in (("utils.py", ["_extract_boxed_answer_at", "extract_boxed_answer"]), ("vllm_sentence_causal.py", ["_normalize_answer_text", "_normalize_mcq_answer", "_extract_answer_from_continuation"])):   # original functions, for the answer without CoT
    src = open("attributions/" + f).read(); defs = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    for n in names: exec(defs[n], ns)
def up(g, ch, nv, qs):   # going up: first value that changes at most 5% of the answers; no-miss: never more traces without an exit than at the lowest value
    avg = lambda v, x: sum(v[x][q] for q in qs) / len(qs); best = next((x for x in g if avg(ch, x) <= EPS + 1e-9), g[-1])
    if not NO_MISS or avg(nv, best) <= avg(nv, g[0]): return best
    return min((x for x in g if avg(nv, x) <= avg(nv, g[0])), key=lambda x: (avg(ch, x), x))
def down(g, ch, nv, qs):   # rule used until now, only for the comparison
    avg = lambda v, x: sum(v[x][q] for q in qs) / len(qs); best = g[-1]
    for x in reversed(g):
        if avg(ch, x) > EPS: break
        best = x
    ok = [x for x in g if avg(nv, x) <= avg(nv, g[0])]; return best if best in ok else min(ok, key=lambda x: (avg(ch, x), x))
def boundary(t):   # position of the CB among the sentences, None with a first-token collision
    a, s = t["attr"], t["sentences"]
    if any(len(c["semantic_labels"]) > 1 and 2 in c["semantic_labels"] for c in a["semantic_guess_labels"]["first_token_collisions"]): return None
    v = [a["target_token_prob_no_cot"]] + [x["semantic_guess"]["final_equivalent_first_token_prob_mass"] for x in a["sentence_spans"]]; J = [y - x for x, y in zip(v, v[1:])]; c = J.index(max(J)); return next((i for i, x in enumerate(s) if x["sentence_index"] >= c), len(s) - 1)
def auroc(x):
    x = sorted(x); r = i = 0; n1 = sum(b for _, b in x); n0 = len(x) - n1
    while i < len(x):
        j = i
        while j < len(x) and x[j][0] == x[i][0]: j += 1
        r += (i + j + 1) / 2 * sum(b for _, b in x[i:j]); i = j
    return (r - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
def table(R):   # R = [(exit or None, CoT used, sentences, CB)] -> Det., Early, Miss, Exact, Delay, Saved
    R = [r for r in R if r[3] is not None]; n = len(R)
    if not n: return None
    D = [r for r in R if r[0] is not None and r[0] >= r[3]]; h = sorted((r[0] - r[3]) / r[2] for r in D)
    return [len(D) / n, sum(r[0] is not None and r[0] < r[3] for r in R) / n, sum(r[0] is None for r in R) / n, sum(r[0] == r[3] for r in D) / n, h[len(h) // 2] if h else 1.0, mean([1 - r[1] for r in R])]
def at(curve, c):   # accuracy of fixed exits at CoT = c
    curve = sorted(curve)
    for (a, y), (b, z) in zip(curve, curve[1:]):
        if a <= c <= b: return y + (z - y) * (c - a) / (b - a) if b > a else max(y, z)
    return curve[-1][1] if c > curve[-1][0] else curve[0][1]
class Table:   # sums by question of (CoT, correct) for each setting, so that every draw is fast
    def __init__(s, Q, keys): s.n = [len(v) for v in Q]; s.t = {x: [(sum(r[x][0] for r in v), sum(r[x][1] for r in v)) for v in Q] for x in keys}; s.ch, s.nv = ({x: [mean([r[x][i] for r in v]) if v else 0.0 for v in Q] for x in keys} for i in (2, 3))
    def __call__(s, x, qs): n = sum(s.n[q] for q in qs); z = s.t[x]; return (sum(z[q][0] for q in qs) / n, sum(z[q][1] for q in qs) / n)
ci = lambda v: (sorted(v)[int(.025 * (len(v) - 1))], sorted(v)[math.ceil(.975 * (len(v) - 1))]); show = lambda r: f"{r[1]:.2f} @{r[0]:.0%}"
old, tuned, res, tun, tab, diffs, off, low = previous("early_exit_final_sweep_k1_nomiss_n3.json"), previous("baselines/learn_to_stop_tuned.json"), {}, {}, {}, {}, [], {}
traces_of = {}; print(f"{'accuracy @CoT':<34}{'no p':>11}{'p = .5':>11}{'3 q, up':>11}{'3 q, down':>11} |{'L2S up':>11}{'L2S down':>11} | ours minus L2S: accuracy, CoT (points)     | ours minus Fixed Exit at the same CoT")
for m in MODELS:
    for d in DATASETS:
        ID = d == "MATH-500"; T = traces(m, d); F = {}
        if m.startswith("gpt"):   # probe of the sweep
            new = {f"q{q['question_id']:04d}_t{int(t['trace_index'])}": t["scored_sentences"] for f in glob.glob(f"{B}/gpt_sweep_probe/{d}/early_exit_q*.json") for q in [json.load(open(f))] for t in q["traces"] if t.get("scored_sentences")}; T = {k: {**t, "sentences": new[k]} for k, t in T.items() if k in new}
        E = {f"q{int(re.findall(r'[0-9]+', os.path.basename(f))[-1]):04d}_t{int(t['trace_index'])}": t.get("experiments") or {} for f in glob.glob(run_dir(m, d) + "/early_exit_q*.json") for t in json.load(open(f))["traces"]}
        X, Y, S, sent = {}, {}, {}, []; f = l2s.PROBS["math", "all"](m, d); pred = {x["key"]: x for x in stream_jsonl(f) if x["key"] in T} if os.path.exists(f) else {}
        for k, t in T.items():
            s, ok, b, r, e = t["sentences"], (lambda a: int(same(t["gt"], str(a or ""), t["domain"]))), boundary(t), {}, {}
            def leave(i):
                if i is None: return 1.0, ok(t["full"]), 0, 1
                j = s[i]["sentence_index"]; a = str(t["attr"]["sentence_spans"][j]["semantic_guess"]["extracted_answer"] or ""); return min(t["tokens"], t["pos"][j] + t["shift"]) / t["tokens"], ok(a), int(not same(t["full"], a, t["domain"])), 0
            for x in [0.0, *P]: i = next((i for i, z in enumerate(s) if z["pred"] == 2 and z["probs"][2] >= x), None); r[x] = leave(i); e[x] = (i, r[x][0], len(s), b)
            r["full"] = leave(None); r["no_cot"] = (1 - E[k]["baseline_nocot"]["saved_fraction"], ok(ns["_extract_answer_from_continuation"](r"Therefore, the final answer is \boxed{", t["attr"].get("no_cot_response") or "")), 0, 0)
            for q in FIXED: r[q] = leave(max(1, math.ceil(len(s) * q / 100)) - 1)
            X.setdefault(t["question"], []).append(r); S.setdefault(t["question"], []).append(e); Y.setdefault(t["question"], [])
            if b is not None: sent += [(z["probs"][2], int(i >= b)) for i, z in enumerate(s)]
            if k in pred:
                x = pred[k]; g = {}; assert not x["in_train"]
                for th in L: i = next((i for i, p in enumerate(x["p"]) if p >= th), None); a = str(x["answer"][-1 if i is None else i] or ""); g[th] = (x["end"][-1 if i is None else i], int(same(t["gt"], a, t["domain"])), int(i is not None and not same(t["full"], a, t["domain"])), int(i is None))
                Y[t["question"]].append(g)
        X, Y, S = list(X.values()), list(Y.values()), list(S.values()); nq = len(X); every = list(range(nq)); U, W = Table(X, [0.0, *P, "full", "no_cot", *FIXED]), Table(Y, L) if pred else None; curve = lambda qs: [U(x, qs) for x in ("no_cot", *FIXED, "full")]
        rng, C, N, chosen = random.Random(0), {k: [] for k in ("up", "down", "L2S up", "L2S down", "d acc", "d cot", "d fix")}, {k: [] for k in ("d acc", "d cot", "d fix")}, []; H = []
        for _ in range(DRAWS):   # same draws as before
            rng.choices(every, k=nq); c = rng.sample(every, 3); rest = [i for i in every if i not in c]; w = rng.choices(rest, k=len(rest)); x = P_MATH if ID else up(P, U.ch, U.nv, c); chosen.append(x); C["up"].append(U(x, rest)); C["down"].append(U(P_MATH if ID else down([0.0, *P], U.ch, U.nv, c), rest))
            if not ID: H.append(table([e[x] for q in rest for e in S[q]]))
            for qs, Z in ((rest, C), (w, N)):
                u = U(x, qs); Z["d fix"].append(u[1] - at(curve(qs), u[0]))
                if W and sum(W.n[q] for q in qs): v = W(up(L, W.ch, W.nv, c), qs); Z["d acc"].append(u[1] - v[1]); Z["d cot"].append(u[0] - v[0])
            if W: C["L2S up"].append(W(up(L, W.ch, W.nv, c), rest)); C["L2S down"].append(W(down(L, W.ch, W.nv, c), rest))
        avg = lambda k: (mean([z[0] for z in C[k]]), mean([z[1] for z in C[k]])) if C[k] else None; main = U(P_MATH, every) if ID else avg("up"); pt = lambda z: {"cot": z[0], "acc": z[1]}
        r = res.setdefault(m, {})[d] = {"questions": nq, "traces": sum(U.n), "full": U("full", every), "no_cot": U("no_cot", every), "fixed": {str(q): U(q, every) for q in FIXED}, "sweep": {"k1_none": pt(U(0.0, every)), **{f"k1_{x}": pt(U(x, every)) for x in (.5, .6, .7, .8, .9)}}, "main": pt(main), "calibrated": {"k1": pt(main)}, "p": sorted(chosen)[DRAWS // 2], "auroc": auroc(sent), "traces_with_cb": sum(e[0.0][3] is not None for v in S for e in v)}
        tab[m, d] = {"no p": table([e[0.0] for v in S for e in v]), ".5": table([e[.5] for v in S for e in v]), "main": table([e[P_MATH] for v in S for e in v]) if ID else [mean([h[i] for h in H if h]) for i in range(6)]}; r["table1"] = tab[m, d]; traces_of[f"{m}|{d}"] = set(T)
        if W: tun[f"{m}|{d}|" + ("same dataset" if ID else "from MATH")] = pt(avg("L2S up"))
        diffs[m, d] = {k: (100 * mean(C[k]), [100 * z for z in N[k]]) for k in N if N[k]}; r["differences"] = {k: [v[0], *ci(v[1])] for k, v in diffs[m, d].items()}; g = lambda k: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["differences"][k]) if k in r["differences"] else "-"
        low[m, d] = (avg("down"), avg("L2S down"))
        print(f"{m + ' ' + d:<34}{show(U(0.0, every)):>11}{show(U(.5, every)):>11}{'-' if ID else show(main):>11}{'-' if ID else show(avg('down')):>11} |{show(avg('L2S up')) if W else '-':>11}{show(avg('L2S down')) if W else '-':>11} | {g('d acc'):>21}  {g('d cot'):>21} | {g('d fix'):>21}", flush=True)
        if not m.startswith("gpt"):   # against the saved results
            o = old[m][d]; off += [max(abs(a - b) for a, b in zip(x, y)) for x, y in [(r["full"], o["full"]), (r["no_cot"], o["no_cot"]), *((r["fixed"][q], o["fixed"][q]) for q in o["fixed"] if q in r["fixed"])]] + [abs(r["sweep"][k]["acc"] - o["sweep"][k]["acc"]) for k in ("k1_none", "k1_0.5")] + ([] if ID else [abs(avg("down")[1] - o["calibrated"]["k1"]["acc"])]); z = tuned.get(f"{m}|{d}|" + ("same dataset" if ID else "from MATH"))
            if z and W: off.append(abs(avg("L2S down")[1] - z["acc"]))
group = {"MATH-500": DATASETS[:1], "other datasets": DATASETS[1:]}; M = {}
for n, ds in group.items():
    K = [(m, d) for m in MODELS for d in ds]; a = lambda f: (mean([f(m, d)["cot"] for m, d in K]), mean([f(m, d)["acc"] for m, d in K])); key = lambda m, d: f"{m}|{d}|" + ("same dataset" if d == "MATH-500" else "from MATH"); M[n] = {"no p": a(lambda m, d: res[m][d]["sweep"]["k1_none"]), "p = .5": a(lambda m, d: res[m][d]["sweep"]["k1_0.5"]), "main": a(lambda m, d: res[m][d]["main"]), "full": (1.0, mean([res[m][d]["full"][1] for m, d in K]))}
    J = [k for k in K if key(*k) in tun]; M[n]["L2S"] = (mean([tun[key(*k)]["cot"] for k in J]), mean([tun[key(*k)]["acc"] for k in J])); dn = tuple(mean([low[k][0][i] for k in K]) for i in (0, 1)); ld = tuple(mean([low[k][1][i] for k in J]) for i in (0, 1)); D = {}
    for k in ("d acc", "d cot", "d fix"): z = [diffs[q][k] for q in K if k in diffs[q]]; D[k] = [mean([x[0] for x in z]), *ci([mean(v) for v in zip(*(x[1] for x in z))])]
    M[n]["differences"] = D; g = lambda k: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*D[k]); ID = n == "MATH-500"
    print(f"{'MEAN ' + n:<34}{show(M[n]['no p']):>11}{show(M[n]['p = .5']):>11}{'-' if ID else show(M[n]['main']):>11}{'-' if ID else show(dn):>11} |{show(M[n]['L2S']):>11}{show(ld):>11} | {g('d acc'):>21}  {g('d cot'):>21} | {g('d fix'):>21}")
base = {}   # the other baselines, on the same traces
for f in ("answer_consistency", "deer", "deer_entropy", "dynasor"):
    for k, v in previous(f"baselines/{f}_traces.json").items():
        if k in traces_of: base.setdefault(f, {})[k] = {s: [mean([float(x[i]) for q, x in r.items() if q in traces_of[k]]) for i in (0, 1)] for s, r in v.items()}
        if k in traces_of and not k.startswith("gpt"): z = previous(f"baselines/{f}.json").get(k, {}); off += [abs(base[f][k][s][1] - z[s][1]) for s in base[f][k] if s in z]
pc = lambda x: f"{100 * x:.0f}"
def cells(V): return " & ".join((lambda a, b: a if a == b else f"{a}--{b}")(pc(min(z)), pc(max(z))) for z in zip(*V))
tex = "\\begin{tabular}{llccccccc}\n\\toprule\n\\textbf{Model} & \\textbf{Eval} & \\textbf{Det.}\\,$\\uparrow$ & \\textbf{Early}\\,$\\downarrow$ & \\textbf{Miss}\\,$\\downarrow$ & \\textbf{Exact}\\,$\\uparrow$ & \\textbf{Delay}\\,$\\downarrow$ & \\textbf{Saved}\\,$\\uparrow$ & \\textbf{AUROC}\\,$\\uparrow$ \\\\\n"
for m in MODELS:
    A = [f"{x:.2f}".lstrip("0") for x in sorted(res[m][d]["auroc"] for d in DATASETS[1:])]; tex += "\\midrule\n\\multirow{4}{*}{\\texttt{" + m + "}}\n" + "".join(f"  & {n} & {cells(V)} & {a} \\\\\n" for n, V, a in (("ID, no $p$", [tab[m, "MATH-500"]["no p"]], f"{res[m]['MATH-500']['auroc']:.2f}".lstrip("0")), ("ID, $p=.5$", [tab[m, "MATH-500"]["main"]], ""), ("OOD, no $p$", [tab[m, d]["no p"] for d in DATASETS[1:]], A[0] if A[0] == A[-1] else f"{A[0]}--{A[-1]}"), ("OOD, $p$ from 3 questions", [tab[m, d]["main"] for d in DATASETS[1:]], "")))
tex += "\\bottomrule\n\\end{tabular}\n"; sh, sd = dict(zip(MODELS, ("Gpt", "Gemma", "Qwen", "Phi"))), dict(zip(DATASETS, ("Math", "Aime", "Zebra", "Gpqa"))); cmd = []; dot = lambda x: f"{x:.2f}".lstrip("0") if x < .995 else "1.00"; add = lambda n, v: cmd.append(f"\\newcommand{{\\res{n}}}{{{v}}}"); sg = lambda x: f"${x:+.1f}$"
def both(n, z): add(n + "Acc", dot(z[1])); add(n + "Cot", pc(z[0]) + "\\%")
two = lambda z: (z["cot"], z["acc"])
for m in MODELS:
    for d in DATASETS:
        r, n = res[m][d], sh[m] + sd[d]; both(n + "Ours", two(r["main"])); both(n + "NoP", two(r["sweep"]["k1_none"])); both(n + "Half", two(r["sweep"]["k1_0.5"])); add(n + "FullAcc", dot(r["full"][1])); add(n + "NoCotAcc", dot(r["no_cot"][1])); add(n + "Auroc", dot(r["auroc"])); add(n + "Traces", r["traces"]); add(n + "Questions", r["questions"]); add(n + "Early", pc(tab[m, d]["main"][1]) + "\\%"); add(n + "EarlyNoP", pc(tab[m, d]["no p"][1]) + "\\%"); z = tun.get(f"{m}|{d}|" + ("same dataset" if d == "MATH-500" else "from MATH"))
        if z: both(n + "LtS", two(z))
        for k, v in r["differences"].items(): w = {"d acc": "VsLtSAcc", "d cot": "VsLtSCot", "d fix": "VsFixed"}[k]; add(n + w, sg(v[0])); add(n + w + "CI", f"$[{v[1]:+.1f}, {v[2]:+.1f}]$")
for g, n in (("MATH-500", "MeanMath"), ("other datasets", "MeanOod")):
    for k, s in (("main", "Ours"), ("no p", "NoP"), ("p = .5", "Half"), ("L2S", "LtS")): both(n + s, M[g][k])
    add(n + "FullAcc", dot(M[g]["full"][1])); add(n + "Auroc", dot(mean([res[m][d]["auroc"] for m in MODELS for d in group[g]])))
    for k, v in M[g]["differences"].items(): w = {"d acc": "VsLtSAcc", "d cot": "VsLtSCot", "d fix": "VsFixed"}[k]; add(n + w, sg(v[0])); add(n + w + "CI", f"$[{v[1]:+.1f}, {v[2]:+.1f}]$")
os.makedirs(OUTDIR, exist_ok=True)
for n, x in (("results.json", res), ("learn_to_stop.json", tun), ("baselines.json", base), ("means.json", M)): json.dump(x, open(f"{OUTDIR}/{n}", "w"), indent=1)
open(f"{OUTDIR}/table1.tex", "w").write(tex); open(f"{OUTDIR}/numbers.tex", "w").write("% generated, do not edit\n" + "\n".join(cmd) + "\n"); print("\nmedian p from 3 questions: " + ", ".join(f"{sh[m]} {sd[d]} {res[m][d]['p']:g}" for m in MODELS for d in DATASETS[1:]) + "\n\n" + tex)
print(f"control against the saved results (not gpt-oss, whose probe changed): {len(off)} compared, {sum(x > 1e-6 for x in off)} different (must be 0)\nsaved in {OUTDIR}: results.json, learn_to_stop.json, baselines.json, means.json, table1.tex, numbers.tex ({len(cmd)} commands)")
