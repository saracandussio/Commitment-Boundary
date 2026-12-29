"""Why is no-guess vs mid-guess hard for the probe? CPU, read-only. For answers different from the final one the label only says whether the confidence
passes tau = p0 + (pn - p0) / 2, which changes from trace to trace and depends on the END of the trace (pn)."""
import sys; sys.path.insert(0, "scripts/baselines")
from common import *
src = (REPO / "scripts/three_states.py").read_text(); exec(src[src.index("def auroc"):src.index("def f1")])

def ranks(v):
    o, r, i = sorted(range(len(v)), key=v.__getitem__), [0] * len(v), 0
    while i < len(o):
        j = i
        while j < len(o) and v[o[j]] == v[o[i]]: j += 1
        for k in o[i:j]: r[k] = (i + j - 1) / 2
        i = j
    return r

def spearman(a, b):
    a, b = ranks(a), ranks(b); ma, mb = sum(a) / len(a), sum(b) / len(b)
    s = sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / s ** .5 if s else None

w = lambda x: "n/a" if x is None else f"{x:.2f}"; res = {}
print(f"{'':<36}{'tau, 10th-90th pct':>20} | within .1 of tau | AUROC no vs mid: all / clear cases | Spearman probe, confidence | AUROC mid vs final (position)")
for m in MODELS:
    for d in DATASETS:
        X, mid, fin, taus = [], [], [], []
        for t in traces(m, d).values():
            sp = t["attr"]["sentence_spans"]; first = True
            for i, s in enumerate(t["sentences"]):
                g, p = sp[s["sentence_index"]]["semantic_guess"], s["probs"]
                if first: taus.append(g["clue_alpha_threshold"]); first = False
                if s["label"]: (fin if s["label"] == 2 else mid).append((p[2], i))
                if s["label"] < 2: X.append((s["label"], p[1] / max(p[0] + p[1], 1e-12), g["clue_alpha_first_token_prob"], g["clue_alpha_threshold"]))
        a = lambda V: auroc([x[1] for x in V if x[0]], [x[1] for x in V if not x[0]]); clear = [x for x in X if (x[0] and x[2] >= .9) or (not x[0] and x[2] <= .4)]; taus.sort()
        r = res[f"{m}|{d}"] = {"tau_p10_p90": [taus[len(taus) // 10], taus[9 * len(taus) // 10]], "near_tau": sum(abs(x[2] - x[3]) < .1 for x in X) / len(X), "auroc_all": a(X), "auroc_clear": a(clear), "clear": [sum(x[0] == c for x in clear) for c in (0, 1)],
            "spearman": spearman([x[1] for x in X], [x[2] for x in X]), "mid_vs_final": auroc([x[0] for x in fin], [x[0] for x in mid]), "mid_vs_final_position": auroc([x[1] for x in fin], [x[1] for x in mid])}
        print(f"{m + ' | ' + d:<36}{taus[len(taus) // 10]:>13.2f} - {taus[9 * len(taus) // 10]:.2f} | {r['near_tau']:>16.0%} | {w(r['auroc_all'])} / {w(r['auroc_clear'])} ({r['clear'][0]} no, {r['clear'][1]} mid) | {w(r['spearman'])} | {w(r['mid_vs_final'])} ({w(r['mid_vs_final_position'])})", flush=True)
json.dump(res, open(f"{B}/mid_guess_diagnosis.json", "w"), indent=1); print(f"saved {B}/mid_guess_diagnosis.json")
