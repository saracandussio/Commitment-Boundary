"""DEER (dynamic early exit; official code cloned in ~/DEER): it asks for a trial answer at some points of the reasoning and stops when its confidence exceeds a threshold.
Prompt, stop strings, token limit, threshold (0.95) and maximum number of attempts (10) are read from their file; Qwen3 uses their Qwen3 version.
Two ways to choose the points (arXiv 2504.15895v3, Sec. 3.2 and 4.1):
  Wait      at every "Wait", as in their code
  entropy   after a "\\n\\n", when the entropy of the next token is above 0.672; not in their code: rule and threshold come from the paper, the rest is identical

  python scripts/baselines/deer.py settings MODEL           CPU  shows the official settings
  python scripts/baselines/deer.py generate MODEL           GPU  trial answers at "Wait" (vLLM)
  python scripts/baselines/deer.py generate MODEL entropy   GPU  entropy after every "\\n\\n", then the trial answers (vLLM); it resumes if interrupted
  python scripts/baselines/deer.py score                    CPU  Wait, their stopping rule, our correctness check -> deer.json
  python scripts/baselines/deer.py score entropy            CPU  Wait and entropy, with 10 attempts (their code) and without a limit (their paper) -> deer_entropy.json"""
import math, sys
from common import *

LAM, ATTEMPTS, MAX_LEN = (.8, .9, .95, .99), 10, 32768

def settings(m):
    f = Path.home() / "DEER" / ("vllm-deer-qwen3.py" if "qwen3" in m.lower() else "vllm-deer.py"); tree = ast.parse(f.read_text())
    every = lambda name: [ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name]
    (prompt, gpqa), (stops,) = sorted(every("answer_prompt_str"), key=len), every("pred_prob_stop_tokens")   # they use a longer prompt for GPQA
    arg = lambda name: next(ast.literal_eval(k.value) for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and any(getattr(a, "value", None) == name for a in n.args) for k in n.keywords if k.arg == "default")
    return {"file": f.name, "prompt": prompt, "prompt_gpqa": gpqa, "stop": stops, "max_tokens": arg("--prob_check_max_tokens"), "policy": arg("--policy"), "threshold": arg("--threshold"), "max_attempts": arg("--max_judge_steps")}

def generate(m):
    trial_answers(m, "deer", settings(m), lambda tok, ids, a, b: [i for i in range(a + 1, b) if "Wait" in tok.decode([ids[i]])], MAX_LEN)

def stop(P, lam, qwen):   # mean probability from the 2nd token on; Qwen3 version: geometric mean, 0 unless the answer ends with </think>
    for x in P[:ATTEMPTS]:
        p = x["probs"][1:]; c = 0 if not p else sum(p) / len(p) if not qwen else math.exp(sum(math.log(max(v, 1e-10)) for v in p) / len(p)) if x["last_token"] == "</think>" else 0
        if c > lam: return x["pos"]

def score(m, d):
    T, A = traces(m, d), read_trials(m, d, "deer")
    return {f"conf>{l}": {k: leave_at(t, stop(A.get(k, []), l, "qwen3" in m.lower())) for k, t in T.items()} for l in LAM}

# ---------- entropy variant
NAME, H_MIN, TOP, CHUNK = "deer_entropy", 0.672, 100, 5000
folder = lambda m: Path(OUT) / NAME / m

def steps(tok, ids, a, b):   # (p, e): p = first token after a "\n\n", e = end of the last token before it that is not blank
    out, tail, e, text = [], "", a, [tok.decode([i]) for i in ids[a:b]]
    for j, s in enumerate(text[:-1]):
        tail = (tail + s)[-2:]; e = a + j + 1 if s.strip() else e
        if tail == "\n\n" and not text[j + 1].startswith("\n") and e > a: out.append((a + j + 1, e))
    return out

def entropy(lp):   # natural log, from the TOP most likely tokens: lower and upper bound, the rest of the mass on one token or spread over 300k
    p = [math.exp(x.logprob) for x in lp.values()]; r = max(0.0, 1 - sum(p)); h = -sum(x * math.log(x) for x in p if x > 0)
    h -= r * math.log(r) if r > 0 else 0
    return h, h + r * math.log(3e5)

def generate_entropy(m):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    todo = [d for d in DATASETS if not (folder(m) / f"{d}.jsonl").exists()]
    if not todo: print(m, "already done"); return
    cfg = settings(m); tok = AutoTokenizer.from_pretrained(HF[m], trust_remote_code=True)
    llm = LLM(model=HF[m], trust_remote_code=True, dtype="auto", enable_prefix_caching=True, max_model_len=MAX_LEN, gpu_memory_utilization=0.9, max_logprobs=TOP)
    one = SamplingParams(seed=0, temperature=1.0, max_tokens=1, logprobs=TOP); trial = SamplingParams(seed=0, max_tokens=cfg["max_tokens"], stop=cfg["stop"], logprobs=1)   # trial answer sampled as for Wait
    for d in todo:
        T = traces(m, d); suffix = tok.encode(cfg["prompt_gpqa"] if d == "GPQA-Diamond" else cfg["prompt"], add_special_tokens=False); pts = []
        for k, t in T.items():
            ids, sp = t["attr"]["full_ids"], t["attr"]["sentence_spans"]; a, b = int(sp[0]["start_pos"]), int(sp[-1]["end_pos"])
            pts += [{"key": k, "method": NAME, "pos": p, "exit": e, "cot_start": a} for p, e in steps(tok, ids, a, b) if p + len(suffix) + cfg["max_tokens"] <= MAX_LEN]
        parts = []
        for c in range(0, len(pts), CHUNK):
            f = folder(m) / f"{d}.{c // CHUNK:04d}.part"; parts.append(f)
            if f.exists(): continue
            rows = pts[c:c + CHUNK]; prompt = lambda x, end=[]: TokensPrompt(prompt_token_ids=list(T[x["key"]]["attr"]["full_ids"][:x["pos"]]) + end)
            for x, o in zip(rows, llm.generate([prompt(x) for x in rows], one)): x["entropy"], x["entropy_max"] = entropy(o.outputs[0].logprobs[0])
            ask = [x for x in rows if x["entropy"] > H_MIN]
            for x, o in zip(ask, llm.generate([prompt(x, suffix) for x in ask], trial) if ask else []):
                g = o.outputs[0]; x["text"] = g.text; x["probs"] = [math.exp(q[i].logprob) for i, q in zip(g.token_ids, g.logprobs)]; x["last_token"] = tok.decode([g.token_ids[-1]])
            write_jsonl(f, rows); print(f"{m} {d}: {min(c + CHUNK, len(pts))} of {len(pts)} steps", flush=True)
        write_jsonl(folder(m) / f"{d}.jsonl", (x for f in parts for x in stream_jsonl(f))); [f.unlink() for f in parts]
        print(f"RESULT {m} {d}: {len(pts)} steps", flush=True)

def stop_within(P, qwen, limit):   # rule of stop(), one attempt at a time so that the limit can be removed
    for x in P[:limit]:
        if stop([x], .95, qwen) is not None: return x.get("exit", x["pos"])

def score_entropy(m, d):
    f, q = folder(m) / f"{d}.jsonl", "qwen3" in m.lower()
    if not f.exists(): return {}
    T, W, E, n, unsure = traces(m, d), read_trials(m, d, "deer"), {}, 0, 0
    for x in stream_jsonl(f):
        n += 1; unsure += x["entropy"] <= H_MIN < x["entropy_max"]
        if "probs" in x: E.setdefault(x["key"], []).append(x)
    for v in E.values(): v.sort(key=lambda x: x["pos"])
    per = lambda A: sum(len(A.get(k, [])) for k in T) / len(T)
    print(f"{m} {d}: attempts per trace Wait {per(W):.1f}, entropy {per(E):.1f} | steps above {H_MIN}: {sum(map(len, E.values())) / max(n, 1):.0%}, undecided {unsure / max(n, 1):.2%}")
    return {f"{a} {b}": {k: leave_at(t, stop_within(A.get(k, []), q, l)) for k, t in T.items()} for a, A in (("Wait", W), ("entropy", E)) for b, l in (("10", 10), ("all", None))}

if __name__ == "__main__":
    what, ent = sys.argv[1], sys.argv[-1] == "entropy"
    if what == "settings": print(settings(sys.argv[2]))
    elif what == "generate": (generate_entropy if ent else generate)(sys.argv[2])
    elif ent: report(NAME, "Wait 10", score_entropy)
    else: P = previous("compare_official_frozen.json"); report("deer", "conf>0.95", score, lambda m, d: {} if os.path.exists(f"{OUT}/deer/{m}/{d}.jsonl") else {f"conf>{l}": (v["cot"], v["acc"]) for l in LAM for v in [P.get(f"{m}|{d}", {}).get("methods", {}).get(f"DEER {l}")] if v})
