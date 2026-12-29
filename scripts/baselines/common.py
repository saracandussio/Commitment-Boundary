"""Shared by all baselines: our traces, our correctness check, paths, scoring. Every baseline is scored on the traces the probe is evaluated on."""
import ast, glob, json, os, re, sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
B = os.environ.get("AUDIT_ROOT", "/share/ai-lab/scandussio"); R = f"{B}/neurohike_outputs_new"; S = "contribution_graphs/sentence_causal/boxed"
SWEEP = f"math-500/{S}/solution_probe_sweeps/safety_window_v2"; OUT = f"{B}/baselines"
DATASETS = ["MATH-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]
HF = {"gpt-oss-20b": "openai/gpt-oss-20b", "gemma-4-26B-A4B-it": "google/gemma-4-26B-A4B-it", "Qwen3-14B": "Qwen/Qwen3-14B", "Phi-4-reasoning-plus": "microsoft/Phi-4-reasoning-plus"}
MODELS = list(HF)

@lru_cache(None)
def check():   # the check used for the training labels, read from the repository and not modified
    from math_verify import parse, verify
    ns = {"re": re, "Any": Any, "Optional": Optional, "List": List, "Dict": Dict, "Tuple": Tuple, "parse": parse, "verify": verify}
    src = (REPO / "attributions/vllm_sentence_causal.py").read_text(); defs = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    for n in ("_normalize_answer_text", "_normalize_mcq_answer", "_math_parse_variants", "_math_verify_with_variants", "_verify_answer_equivalence"): exec(defs[n], ns)
    return ns["_verify_answer_equivalence"]

@lru_cache(None)
def same(ref, ans, dom): return bool(check()(ref, ans, dom)["equivalent"])

def run_dir(m, d):    # early-exit results of the probe
    if m.startswith("Phi"): return f"{R}/{m}/{SWEEP}/layer50_last128/early_exit_paper_{'math-500' if d == 'MATH-500' else d}"
    if m.startswith("gemma") and d == "MATH-500": return f"{R}/{m}/{SWEEP}/layer100_last64/early_exit_paper_math-500_merged"
    return glob.glob(f"{B}/daniel_early_exit/{m}/MATH-500/{S}/*/early_exit_{d}_main_grid")[0]

def attr_dir(m, d):   # sentence-level attribution files
    c = [x for x in glob.glob(f"{R}/{m}/*") if os.path.basename(x).lower() == d.lower()]
    return max(c, key=lambda x: len(glob.glob(f"{x}/{S}/question_*.json"))) + f"/{S}"

def liu_wang_dir(m, d):   # partial answers and hidden states with the sentences of Liu & Wang
    root = next((p for p in (f"{B}/answer_convergence_{m}/{m}", f"{B}/answer_convergence/{m}") if os.path.isdir(p)), f"{B}/answer_convergence_{m}/{m}")
    return Path(next((p for p in glob.glob(root + "/*") if os.path.basename(p).lower() == d.lower()), f"{root}/{d}"))

def stream_jsonl(p):   # one row at a time: the files with the partial answers repeat the text up to every sentence and do not fit in memory
    with open(p) as f:
        for l in f:
            if l.strip(): yield json.loads(l)

def read_jsonl(p): return list(stream_jsonl(p))

def write_jsonl(p, rows):   # never leaves a half-written file
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{p}.tmp", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    os.replace(f"{p}.tmp", p)

def official(repo, name):   # module of an official repository cloned in the home folder
    sys.path.insert(0, str(Path.home() / repo / "src")); return __import__(name)

def traces(m, d):   # {key: trace} for the traces of the probe evaluation
    out = {}
    for fn in sorted(glob.glob(run_dir(m, d) + "/early_exit_q*.json")):
        q = json.load(open(fn)); qid = int(re.findall(r"[0-9]+", os.path.basename(fn))[-1]); af = f"{attr_dir(m, d)}/question_{qid:04d}.json"
        if not os.path.exists(af): continue
        A = {t["trace_index"]: t for t in json.load(open(af))["traces"] if not t.get("skipped")}
        for t in q["traces"]:
            E, s, a = t.get("experiments") or {}, t.get("scored_sentences") or [], A.get(t["trace_index"])
            if not s or a is None or "baseline_fixed_p50" not in E: continue
            g, ref = a["semantic_guess_labels"], E["baseline_fixed_p50"]; pos = {x["sentence_index"]: x["end_pos"] for x in s}
            out[f"q{qid:04d}_t{int(t['trace_index'])}"] = {"question": qid, "gt": str(q["GT_answer"]), "domain": g["answer_domain"], "full": str(g["full_cot_extracted_answer"] or ""), "attr": a,
                "sentences": s, "pos": pos, "tokens": ref["n_cot_tokens_total"], "shift": ref["n_cot_tokens_kept"] - pos[ref["exit_sentence_idx"]]}
    return out

def leave_at(t, p):   # exit at token p: first of our sentences that ends there or later -> (CoT used, correct); None = never exits
    i = None if p is None else next((i for i, x in enumerate(t["sentences"]) if x["end_pos"] >= p), None)
    if i is None: return 1.0, same(t["gt"], t["full"], t["domain"])
    j = t["sentences"][i]["sentence_index"]; ans = str(t["attr"]["sentence_spans"][j]["semantic_guess"]["extracted_answer"] or "")
    return min(t["tokens"], t["pos"][j] + t["shift"]) / t["tokens"], same(t["gt"], ans, t["domain"])

def trial_answers(m, method, cfg, cuts, max_len):   # DEER and Dynasor: trial answers generated from our traces, one file per dataset, finished files are skipped
    import math
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    own = lambda d: "prompt_gpqa" in cfg and d == "GPQA-Diamond"   # DEER has its own prompt for GPQA; the runs of December 2026 used the one for math
    todo = [d for d in DATASETS if not os.path.exists(f"{OUT}/{method}/{m}/{d}.jsonl") and (own(d) or not os.path.exists(f"{B}/official_baselines/{m}/{d}.jsonl"))]
    if not todo: print(m, "already done"); return
    tok = AutoTokenizer.from_pretrained(HF[m], trust_remote_code=True)
    llm = LLM(model=HF[m], trust_remote_code=True, dtype="auto", enable_prefix_caching=True, max_model_len=max_len, gpu_memory_utilization=0.9)
    # DEER leaves the sampling of the trial answer at the vLLM default (temperature 1); the seed only makes the run repeatable
    par = SamplingParams(seed=0, max_tokens=cfg["max_tokens"], stop=cfg["stop"], logprobs=1) if method == "deer" else SamplingParams(seed=0, temperature=cfg["temperature"], top_p=cfg["top_p"], max_tokens=cfg["max_tokens"])
    for d in todo:
        prompts, meta = [], []; suffix = tok.encode(cfg["prompt_gpqa"] if own(d) else cfg["prompt"], add_special_tokens=False)
        for k, t in traces(m, d).items():
            ids, sp = list(t["attr"]["full_ids"]), t["attr"]["sentence_spans"]; a, b = int(sp[0]["start_pos"]), int(sp[-1]["end_pos"])
            for p in cuts(tok, ids, a, b):
                if p + len(suffix) + cfg["max_tokens"] <= max_len: prompts.append(TokensPrompt(prompt_token_ids=ids[:p] + suffix)); meta.append({"key": k, "method": method, "pos": p, "cot_start": a})
        for x, o in zip(meta, llm.generate(prompts, [par] * len(prompts))):
            c = o.outputs[0]; x["text"] = c.text
            if method == "deer": x["probs"] = [math.exp(q[i].logprob) for i, q in zip(c.token_ids, c.logprobs)]; x["last_token"] = tok.decode([c.token_ids[-1]])
        write_jsonl(f"{OUT}/{method}/{m}/{d}.jsonl", meta); print(f"{m} {d}: {len(meta)} trial answers", flush=True)

def read_trials(m, d, method):   # {key: trial answers in order}; the runs of December 2026 hold both methods in one file
    f, out = f"{OUT}/{method}/{m}/{d}.jsonl", {}
    for x in read_jsonl(f if os.path.exists(f) else f"{B}/official_baselines/{m}/{d}.jsonl"):
        if x["method"] == method: out.setdefault(x["key"], []).append(x)
    for v in out.values(): v.sort(key=lambda x: x["pos"])
    return out

def report(name, main, run, old=None, only=None):
    """run(m, d) -> {setting: {key: (CoT used, correct)}}. Saves <name>.json (means) and <name>_traces.json (every trace); old(m, d) -> {setting: (CoT, accuracy)} already published numbers."""
    res, every, bad, checked = {}, {}, 0, 0
    for m in MODELS:
        for d in DATASETS:
            r = run(m, d)
            if not r: continue
            M = {k: [sum(float(x[i]) for x in v.values()) / len(v) for i in (0, 1)] for k, v in r.items()}; res[f"{m}|{d}"] = M; every[f"{m}|{d}"] = r
            for k, p in ((old(m, d) if old else None) or {}).items():
                if k in M: checked += 1; bad += max(abs(a - b) for a, b in zip(p, M[k])) > 1e-9
            print(f"{m:<22}{d:<14}" + "  ".join(f"{k}{'*' if k.endswith(main) else ''}: {y:.2f} @{x:.0%}" for k, (x, y) in M.items()) + f"   ({min(map(len, r.values()))} traces)", flush=True)
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/{name}.json", "w"), indent=1); json.dump(every, open(f"{OUT}/{name}_traces.json", "w"))
    print(f"* = setting of the authors, accuracy @ CoT used\nsaved {OUT}/{name}.json and {name}_traces.json" + (f"\nagainst the previous scripts: {checked} numbers compared, {bad} different (must be 0)" if old else ""))

def previous(file):
    p = f"{B}/{file}"; return json.load(open(p)) if os.path.exists(p) else {}
