"""Can the probe tell no-guess, mid-guess and final-guess apart, sentence by sentence? CPU, read-only, on the test traces of evaluate_probe.py.
AUROC no-guess vs mid-guess = the distinction a binary stop / continue probe does not make; "position" = same AUROC using only how far the sentence is in the trace."""
import random, sys; sys.path.insert(0, "scripts/baselines")
from common import *

def auroc(pos, neg):   # probability that a random positive scores higher than a random negative (ties count half)
    if not pos or not neg: return None
    v = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg]); i, s = 0, 0.0
    while i < len(v):
        j = i
        while j < len(v) and v[j][0] == v[i][0]: j += 1
        s += sum(y for _, y in v[i:j]) * (i + j + 1) / 2; i = j
    return (s - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def f1(C):   # C[label][prediction]
    out = []
    for c in range(3):
        tp, pred, lab = C[c][c], sum(C[r][c] for r in range(3)), sum(C[c]); out.append((tp / pred if pred else 0, tp / lab if lab else 0, 2 * tp / (pred + lab) if pred + lab else 0))
    return out

res = {}
print(f"{'':<36}{'sentences no/mid/final':>24} | {'F1 no':>6}{'F1 mid':>7}{'F1 final':>9} | mid-guess P / R | macro-F1 [95% CI] | AUROC no vs mid (position)")
for m in MODELS:
    for d in DATASETS:
        Q, S0, S1, P0, P1 = {}, [], [], [], []
        for t in traces(m, d).values():
            C = Q.setdefault(t["question"], [[0] * 3 for _ in range(3)])
            for i, s in enumerate(t["sentences"]):
                C[s["label"]][s["pred"]] += 1
                if s["label"] < 2: p = s["probs"]; x = p[1] / max(p[0] + p[1], 1e-12); (S1 if s["label"] else S0).append(x); (P1 if s["label"] else P0).append(i)
        Q = list(Q.values()); tot = lambda L: [[sum(q[r][c] for q in L) for c in range(3)] for r in range(3)]; C = tot(Q); F = f1(C); macro = lambda C: sum(x[2] for x in f1(C)) / 3
        rng = random.Random(0); b = sorted(macro(tot(rng.choices(Q, k=len(Q)))) for _ in range(1000)); n = [sum(r) for r in C]; a, z = auroc(S1, S0), auroc(P1, P0)
        res[f"{m}|{d}"] = {"confusion": C, "precision_recall_f1": F, "macro_f1": macro(C), "macro_f1_ci": [b[25], b[974]], "auroc_no_vs_mid": a, "auroc_position": z, "questions": len(Q)}
        w = lambda x: "n/a" if x is None else f"{x:.2f}"
        print(f"{m + ' | ' + d:<36}{'/'.join(f'{x / sum(n):.0%}' for x in n):>24} | {F[0][2]:>6.2f}{F[1][2]:>7.2f}{F[2][2]:>9.2f} | {F[1][0]:.2f} / {F[1][1]:.2f}     | {macro(C):.2f} [{b[25]:.2f}-{b[974]:.2f}]  | {w(a)} ({w(z)})", flush=True)
json.dump(res, open(f"{B}/three_states.json", "w"), indent=1); print(f"saved {B}/three_states.json")
