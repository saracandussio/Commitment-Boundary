# appendix tables of the sweep in the style of the paper, k = 2, boundary metrics against the CB (largest jump). All the probes; ours has the name in bold. Prints LaTeX and saves one new file
import sys; sys.path.insert(0, "scripts/baselines")
from common import *
OURS = {"gpt-oss-20b": "solution_probe_sweeps/safety_window_v2/layer100_last256", "gemma-4-26B-A4B-it": "solution_probe_sweeps/safety_window_v2/layer100_last64", "Qwen3-14B": "solution_probe_sweeps/safety_window_v2/layer90_last64", "Phi-4-reasoning-plus": "solution_probe_sweeps/safety_window_v2/layer50_last128"}
LABEL = dict(zip(OURS, ("gpt", "gemma", "qwen", "phi"))); UP = [0, 1, 0, 1, 1, 1, 1]; tex = []   # 1 = higher is better
HEAD = r"""\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrcrccccccc}
\toprule
& & & & \multicolumn{4}{c}{\textbf{Boundary}} & \multicolumn{3}{c}{\textbf{Class-2}} \\
\cmidrule(lr){5-8} \cmidrule(lr){9-11}
\textbf{Config} & \textbf{Layer} & \textbf{Agg} & \textbf{Window}
    & \textbf{Early} $\downarrow$ & \textbf{Detect} $\uparrow$ & \textbf{Miss} $\downarrow$ & \textbf{Saved} $\uparrow$
    & \textbf{P} $\uparrow$ & \textbf{R} $\uparrow$ & \textbf{F1} $\uparrow$ \\
\midrule
"""
for m in MODELS:
    f = f"{B}/math_threshold/{m}/sweep.json"
    if not os.path.exists(f): print(f"% {m}: job not finished"); continue
    D = json.load(open(f)); [x.pop("solution_probe_semantic_three_way_last", None) for x in (D["probes"], *(t["scores"] for t in D["traces"]))]; A = {}; R = {n: [] for n in D["probes"]}; H = {n: [0, 0, 0] for n in R}
    for q in {t["question"] for t in D["traces"]}: A.update({(q, t["trace_index"]): t for t in json.load(open(f"{attr_dir(m, 'MATH-500')}/question_{q:04d}.json"))["traces"] if not t.get("skipped")})
    for t in D["traces"]:
        a = A[t["question"], t["trace"]]; S = a["sentence_spans"]; Y = [int(s["semantic_guess"]["semantic_label"]) for s in S]; E = [int(s["end_pos"]) for s in S]; total = max(E[-1] - int(S[0]["start_pos"]), 1)
        v = [a["target_token_prob_no_cot"]] + [s["semantic_guess"]["final_equivalent_first_token_prob_mass"] for s in S]; J = [y - x for x, y in zip(v, v[1:])]; c = J.index(max(J))
        ok = not any(len(z["semantic_labels"]) > 1 and 2 in z["semantic_labels"] for z in a["semantic_guess_labels"]["first_token_collisions"])
        for n, s in t["scores"].items():
            for i, p, _ in s: H[n][0] += p == 2 and Y[i] == 2; H[n][1] += p == 2; H[n][2] += Y[i] == 2
            i = next((s[j + 1][0] for j in range(len(s) - 1) if s[j][1] == s[j + 1][1] == 2), None)
            if ok: R[n].append((i is not None and i < c, i is not None and i >= c, i is None, 0.0 if i is None else (E[-1] - E[i]) / total))
    rows = {}
    for n, r in R.items(): tp, pp, ap = H[n]; P, C = tp / max(pp, 1), tp / max(ap, 1); rows[n] = [sum(x[j] for x in r) / len(r) for j in range(4)] + [P, C, 2 * P * C / max(P + C, 1e-9)]
    best = [(max if u else min)(f"{r[j]:.2f}" for r in rows.values()) for j, u in enumerate(UP)]; name = lambda c: f"layer{ {0: 50, 1: 80, 2: 90, 3: 100}[depth.index(c['layer'])] }\\_{c['agg']}{c['window'] or ''}"
    depth = sorted({c["layer"] for c in D["probes"].values()}); depth = depth if len(depth) == 4 else [None] * (4 - len(depth)) + depth
    key = lambda n: (-D["probes"][n]["layer"], D["probes"][n]["agg"] != "last", -(D["probes"][n]["window"] or 10 ** 9), n != OURS[m], n); seen, body, last = {}, [], None
    for n in sorted(rows, key=key):
        c = D["probes"][n]; g = (c["layer"], c["agg"]); k = (*g, c["window"]); seen[k] = seen.get(k, 0) + 1
        if last is not None and g != last: body.append("\\midrule")
        last = g; x = f"\\texttt{{{name(c)}}}"; x = f"\\textbf{{{x}}}" if n == OURS[m] else x
        body.append(x + ("$^{\\ast}$" if seen[k] > 1 else "") + f" & {c['layer']} & {c['agg']} & {c['window'] or '--'} & " + " & ".join(f"\\textbf{{{v:.2f}}}" if f"{v:.2f}" == b else f"{v:.2f}" for v, b in zip(rows[n], best)) + " \\\\")
    cap = "\\begin{table*}[t]\n\\caption{\n    \\textbf{Probe sweep results on MATH-500 (\\texttt{" + m + "}).}\n    All boundary metrics are reported at operating point $k{=}2$ and computed with respect to the commitment boundary $i^*$.\n    Early-fire and miss rates are lower-is-better; all others are higher-is-better.\n    The best value per column is \\textbf{bold}; the configuration used in the paper has its name in \\textbf{bold}." + ("\n    $^{\\ast}$: same configuration, separate training run." if max(seen.values()) > 1 else "") + "\n}\n\\label{tab:probe-sweep-" + LABEL[m] + "}\n"
    tex.append(cap + HEAD + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}"); print(f"% {m}: {len(rows)} probes, {len({t['question'] for t in D['traces']})} questions, {len(D['traces'])} traces, CB defined in {len(R[OURS[m]])}")
print("\n" + "\n\n".join(tex))
if len(tex) == 4: open(f"{B}/math_threshold/sweep_tables_final.tex", "w").write("\n\n".join(tex) + "\n"); print(f"\n% saved {B}/math_threshold/sweep_tables_final.tex")
