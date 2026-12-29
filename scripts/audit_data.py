"""Read-only consistency audit of the early-exit data and of the correctness check. Writes only audit_report.json and audit_manual_check.csv."""
import ast, csv, glob, json, os, random, re, sys
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from math_verify import parse, verify

ns = {"re": re, "Any": Any, "Optional": Optional, "List": List, "Dict": Dict, "Tuple": Tuple, "parse": parse, "verify": verify}
for f, names in (("utils.py", ["_extract_boxed_answer_at", "extract_boxed_answer"]),
                 ("vllm_sentence_causal.py", ["_normalize_answer_text", "_normalize_mcq_answer", "_extract_answer_from_continuation", "_math_parse_variants", "_math_verify_with_variants", "_verify_answer_equivalence"]),
                 ("solution_probe_early_exit_exps.py", ["check_correct", "_passes_class2_gate", "_first_class2_run"])):
    src = open("attributions/" + f).read(); defs = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    for n in names: exec(defs[n], ns)
extract = lambda g: ns["_extract_answer_from_continuation"](r"Therefore, the final answer is \boxed{", g or "")
eq = lru_cache(None)(lambda ref, ans, dom: ns["_verify_answer_equivalence"](ref, ans, dom))
same = lambda ref, ans, dom: bool(eq(ref, ans, dom)["equivalent"])

B = os.environ.get("AUDIT_ROOT", "/share/ai-lab/scandussio"); S = "contribution_graphs/sentence_causal/boxed"; R = f"{B}/neurohike_outputs_new"
SWEEP = f"math-500/{S}/solution_probe_sweeps/safety_window_v2"
DATASETS = ["MATH-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]
MODELS = ["gpt-oss-20b", "gemma-4-26B-A4B-it", "Qwen3-14B", "Phi-4-reasoning-plus"]
DOMAIN = {"MATH-500": "math", "AIME2025": "math", "ZebraLogic": "mcq", "GPQA-Diamond": "mcq"}

def run_dirs(m, d):
    if m.startswith("Phi"): return [f"{R}/{m}/{SWEEP}/layer50_last128/early_exit_paper_{'math-500' if d == 'MATH-500' else d}"]
    if m.startswith("gemma") and d == "MATH-500": return [f"{R}/{m}/{SWEEP}/layer100_last64/early_exit_paper_math-500_merged"]
    return sorted(glob.glob(f"{B}/daniel_early_exit/{m}/MATH-500/{S}/*/early_exit_{d}_main_grid"))

def attr_dirs(m, d):
    c = [f"{x}/{S}" for x in glob.glob(f"{R}/{m}/*") if os.path.basename(x).lower() == d.lower()]
    return sorted((x for x in c if glob.glob(f"{x}/question_*.json")), key=lambda x: -len(glob.glob(f"{x}/question_*.json")))

V = json.load(open(f"{B}/early_exit_all_thresholds_v2.json")); report, fails, manual = {}, 0, {}
gt_by_question = {}
def line(level, text, n, tot, ex=None):   # level: "!" must be zero, "i" information only
    global fails
    bad = level == "!" and n > 0; fails += bad
    print(f"   {'FAIL' if bad else ' ok ' if level == '!' else 'info'}  {text:<66}{n:>7} / {tot}" + (f"   e.g. {ex}" if ex is not None and n else ""), flush=True)

for m in MODELS:
    for d in DATASETS:
        print(f"\n=== {m} | {d}", flush=True); c, ex, dom0 = Counter(), {}, DOMAIN[d]
        def hit(k, cond, where=None):
            c[k + "#"] += 1
            if cond: c[k] += 1; ex.setdefault(k, where)
        rd, ad = run_dirs(m, d), attr_dirs(m, d)
        if len(rd) != 1 or not ad: print(f"   FAIL  run folders found: {len(rd)}, attribution folders: {len(ad)}"); fails += 1
        if not rd or not ad: continue
        rd, main = rd[0], ad[0]; print(f"         run  {rd}\n         attr {main}" + (f"\n         (also: {', '.join(ad[1:])})" if ad[1:] else ""))
        files = sorted(glob.glob(rd + "/early_exit_q*.json")); lost, rows, answers, recount = Counter(), {}, Counter(), {}
        split = next((p for p in (f"{os.path.dirname(rd)}/question_split.json", f"{os.path.dirname(os.path.dirname(rd))}/question_split.json", f"{main}/question_split.json") if os.path.exists(p)), None)
        heldin = set(json.load(open(split))["probe_train"] + json.load(open(split))["probe_val"]) if split and d == "MATH-500" else set()
        for f in files:
            q = json.load(open(f)); qid = int(re.findall(r"[0-9]+", os.path.basename(f))[-1]); gt = str(q["GT_answer"]); af = f"{main}/question_{qid:04d}.json"
            hit("no_attr", not os.path.exists(af), qid)
            if d == "MATH-500": hit("leak", qid in heldin, qid)
            if not os.path.exists(af): lost["no attribution file"] += len(q["traces"]); continue
            aq = json.load(open(af)); hit("gt_diff", str(aq.get("GT_answer")) != gt, (qid, gt, aq.get("GT_answer")))
            prev = gt_by_question.setdefault((d, qid), gt); hit("gt_model", prev != gt, (qid, prev, gt))
            hit("gt_self", not same(gt, gt, dom0), (qid, gt)); hit("gt_parse", dom0 == "math" and not any(parse(v) for v in ns["_math_parse_variants"](gt)), (qid, gt))
            hit("gt_letter", dom0 == "mcq" and not re.fullmatch(r"\(?[A-Za-z]\)?\.?", gt.strip()), (qid, gt))
            idx = [t["trace_index"] for t in q["traces"]]; aidx = [t["trace_index"] for t in aq["traces"] if not t.get("skipped")]
            hit("dup", len(set(idx)) < len(idx) or len(set(aidx)) < len(aidx), qid)
            A = {t["trace_index"]: t for t in aq["traces"] if not t.get("skipped")}
            for t in aq["traces"]:
                if t.get("skipped"): lost["not analysed: " + str(t.get("skip_reason"))] += 1
            for t in q["traces"]:
                E, s, a, w = t.get("experiments") or {}, t.get("scored_sentences") or [], A.get(t["trace_index"]), (qid, t["trace_index"])
                for n, r in E.items():
                    if r.get("correct") is not None and not r.get("skipped"): x = recount.setdefault(n, [0, 0]); x[0] += bool(r["correct"]); x[1] += 1
                if not s or "baseline_fixed_p50" not in E: lost["incomplete run"] += 1; continue
                if a is None: lost["no attribution trace"] += 1; continue
                g, sp = a["semantic_guess_labels"], a["sentence_spans"]; full = str(g["full_cot_extracted_answer"] or "")
                hit("domain", g["answer_domain"] != dom0, (w, g["answer_domain"])); hit("count", len(s) != len(sp), (w, len(s), len(sp)))
                al = [(x, sp[x["sentence_index"]]) for x in s if x["sentence_index"] < len(sp)]
                hit("text", any(x.get("text") != y.get("text") for x, y in al), w); hit("pos", any((x["start_pos"], x["end_pos"]) != (y.get("start_pos"), y.get("end_pos")) for x, y in al), w)
                hit("label", any(x["label"] != y.get("semantic_label", y["semantic_guess"].get("semantic_label")) for x, y in al), w)
                hit("argmax", any(x["pred"] != max(range(len(x["probs"])), key=x["probs"].__getitem__) for x in s), w)
                hit("full_empty", not full, w)
                for y in sp:   # stored label = does the forced answer match the full-CoT answer? recompute it
                    sg = y["semantic_guess"]; ans = str(sg["extracted_answer"] or ""); raw = sg.get("raw_semantic_label", sg.get("semantic_label"))
                    if raw is not None and g.get("full_cot_extracted_answer"): hit("relabel", (raw == 2) != same(full, ans, dom0), (w, y["sentence_index"], full, ans, raw))
                    hit("cut", "}" not in (sg.get("generated_continuation") or "}"), (w, y["sentence_index"])); answers[(gt, ans)] += 1
                answers[(gt, full)] += 1
                pos = {x["sentence_index"]: x["end_pos"] for x in s}; ref = E["baseline_fixed_p50"]; tot = ref["n_cot_tokens_total"]; shift = ref["n_cot_tokens_kept"] - pos[ref["exit_sentence_idx"]]
                for k in (1, 2, 5, 10):
                    i = ns["_first_class2_run"](s, k); j = None if i is None else s[i]["sentence_index"]
                    rows.setdefault(f"k{k}_none", []).append((1.0, same(gt, full, dom0)) if i is None else (min(tot, pos[j] + shift) / tot, same(gt, str(sp[j]["semantic_guess"]["extracted_answer"] or ""), dom0)))
                    if f"early_exit_k{k}" in E: hit("exit", E[f"early_exit_k{k}"]["exit_sentence_idx"] != j, (w, k))
                rows.setdefault("full", []).append((1.0, same(gt, full, dom0)))
                for n in ("baseline_full", "baseline_fixed_p50", "baseline_fixed_p70", "baseline_fixed_p90"):   # same saved text, old check vs new check; then same check, saved text vs 64-token forced answer
                    r = E.get(n) or {}; txt = r.get("generated")
                    if txt is None or r.get("correct") is None: continue
                    raw = extract(txt) or txt; new = same(gt, raw, dom0); j = r.get("exit_sentence_idx"); forced = same(gt, full if j is None else str(sp[j]["semantic_guess"]["extracted_answer"] or ""), dom0)
                    hit("oldstored", bool(ns["check_correct"](txt, gt)) != bool(r["correct"]), (w, n)); hit("oldfp", bool(r["correct"]) and not new, (w, n, gt, txt[:40])); hit("oldfn", not r["correct"] and new, (w, n, gt, txt[:40])); hit("gen", new != forced, (w, n, gt, txt[:40]))
        sm = f"{rd}/summary.json"; SE = json.load(open(sm)).get("experiments", {}) if os.path.exists(sm) else {}
        for n, (good, tot) in recount.items():
            if n in SE and SE[n].get("accuracy") is not None: hit("summary", abs(SE[n]["accuracy"] - good / tot) > 1e-6, (n, f"files {good}/{tot}={good / tot:.4f}", f"summary {SE[n]['accuracy']:.4f}"))
        pts = {n: [sum(x) / len(v) for x in zip(*v)] for n, v in rows.items()}
        for n, p in pts.items(): old = V[m][d]["points"][n]; hit("points", max(abs(a - b) for a, b in zip(p, old)) > 1e-6, (n, [round(x, 4) for x in p], [round(x, 4) for x in old]))
        nt = len(rows.get("full", [])); hit("n", nt != V[m][d]["n"] if not (m.startswith("gemma") and d == "MATH-500") else False, (nt, V[m][d]["n"]))
        pairs = [(g_, a_, eq(g_, a_, dom0)) for g_, a_ in answers if a_]
        for g_, a_, e in pairs:
            hit("error", bool(e.get("error")), (g_, a_, str(e.get("error"))[:60])); hit("asym", e["equivalent"] != same(a_, g_, dom0), (g_, a_))
            if dom0 == "mcq": hit("notletter", not re.fullmatch(r"\(?[A-Za-z]\)?\.?", a_.strip()), (g_, a_[:50]))
            exact = ns["_normalize_answer_text"](g_) == ns["_normalize_answer_text"](a_)
            kind = "accepted, not identical" if e["equivalent"] and not exact else "rejected, similar text" if not e["equivalent"] and SequenceMatcher(None, g_, a_).ratio() > .6 else "accepted, identical" if e["equivalent"] else "rejected"
            manual.setdefault((d, kind), {})[(g_, a_)] = e["equivalent"]
        print(f"         {len(files)} questions, {nt} traces used" + (f" | split file: {split}" if d == "MATH-500" else "") + "".join(f"\n         left out: {v} {k}" for k, v in lost.items()))
        print("   -- data")
        for k, lv, txt in (("no_attr", "!", "questions without attribution file"), ("leak", "!", "MATH questions also used to train/validate the probe"), ("dup", "!", "questions with duplicated traces"),
                           ("gt_diff", "!", "ground truth differs between run and attribution file"), ("gt_model", "!", "ground truth differs from the other models"), ("count", "!", "traces with a different number of sentences"),
                           ("text", "!", "traces with different sentence text"), ("pos", "!", "traces with different token positions"), ("label", "!", "traces with different labels"), ("argmax", "!", "traces where pred is not the argmax"),
                           ("exit", "!", "exits different from the saved ones"), ("points", "!", "curve points different from early_exit_all_thresholds_v2"), ("n", "!", "number of traces different from it"), ("summary", "!", "summary.json accuracies different from the question files")):
            if c[k + "#"]: line(lv, txt, c[k], c[k + "#"], ex.get(k))
        if d == "MATH-500" and not split: print("   info  split file not found: train/test separation NOT checked")
        print("   -- correctness check")
        for k, lv, txt in (("domain", "!", "traces with the wrong answer domain"), ("gt_self", "!", "ground truths not equal to themselves"), ("gt_parse", "i", "math ground truths that cannot be parsed"), ("gt_letter", "i", "ground truths that are not a single letter"),
                           ("relabel", "!", "training labels not reproduced by this check"), ("error", "i", "answer pairs with a verifier error"), ("asym", "i", "answer pairs where swapping the order changes the verdict"),
                           ("notletter", "i", "multiple-choice answers that are not a single letter"), ("full_empty", "i", "traces with an empty full-CoT answer"), ("cut", "i", "forced answers cut before the closing brace"),
                           ("oldstored", "i", "old check not reproduced on the saved text"), ("oldfp", "i", "same text: old check says right, new says wrong"), ("oldfn", "i", "same text: old check says wrong, new says right"),
                           ("gen", "i", "new check: saved short text vs 64-token answer disagree")):
            if c[k + "#"]: line(lv, txt, c[k], c[k + "#"], ex.get(k))
        report[f"{m}|{d}"] = {"counts": dict(c), "examples": {k: str(v) for k, v in ex.items()}, "left_out": dict(lost), "traces": nt, "points": pts}

rng, out = random.Random(0), []
for (d, kind), P in sorted(manual.items()):
    P = list(P.items()); rng.shuffle(P); n = {"accepted, not identical": 10, "rejected, similar text": 10}.get(kind, 3)
    out += [(d, kind, g_, a_, "right" if v else "wrong") for (g_, a_), v in P[:n]]
rng.shuffle(out)
with open(f"{B}/audit_manual_check.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dataset", "ground_truth", "model_answer", "YOUR_VERDICT (right/wrong)", "", "", "", "script_verdict", "type"]); w.writerows([(d, g_, a_, "", "", "", "", v, k) for d, k, g_, a_, v in out])
json.dump(report, open(f"{B}/audit_report.json", "w"), indent=1)
print(f"\n{'ALL CHECKS PASSED' if not fails else str(fails) + ' CHECKS FAILED'}\nsaved {B}/audit_report.json and {B}/audit_manual_check.csv ({len(out)} answers to check by hand)")
