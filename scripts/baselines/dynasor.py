"""Dynasor-CoT (official code cloned in ~/Dynasor): asks for a trial answer every few tokens and stops after N equal, confident answers in a row.
Prompt, sampling and token limit are read from their file; the effort levels are theirs (mid is the default of the paper comparison).

  python scripts/baselines/dynasor.py settings         CPU  shows the official settings
  python scripts/baselines/dynasor.py generate MODEL   GPU  trial answers on our traces (vLLM)
  python scripts/baselines/dynasor.py score            CPU  their stopping rule, our correctness check"""
import sys
from common import *

EFFORT = {"mild": (8, 64), "low": (5, 64), "mid": (3, 64), "high": (2, 64), "crazy": (2, 32)}   # answers in a row, tokens between probes
HESITATION, MAX_LEN = ["wait", "hold", "but", "okay", "no", "hmm"], 32768

def settings():
    fn = next(n for n in ast.parse((Path.home() / "Dynasor/dynasor/core/cot.py").read_text()).body if getattr(n, "name", "") == "openai_chat_completion_stream")
    probe = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "probe"); kw = {k.arg: k.value.value for k in probe.keywords if isinstance(k.value, ast.Constant)}
    return {"prompt": ast.literal_eval(fn.args.defaults[-1]), "temperature": kw["temperature"], "top_p": kw["top_p"], "max_tokens": kw["max_tokens"], "interval": 32}   # 32 = finest effort level, contains 64

def generate(m):
    s = settings(); trial_answers(m, "dynasor", s, lambda tok, ids, a, b: range(a, b, s["interval"]), MAX_LEN)

def boxed(s):
    depth = 0
    for i, c in enumerate(s):
        if c == "{": depth += 1
        elif c == "}":
            if not depth: return s[:i]
            depth -= 1
    return ""

def stop(P, n, step, dom):   # it exits after the chunk generated while waiting for the last trial answer
    P = [x for x in P if (x["pos"] - x["cot_start"]) % step == 0]; A = [boxed(x["text"]) for x in P]; ok = [bool(a) and not any(w in x["text"].lower() for w in HESITATION) for a, x in zip(A, P)]
    for i in range(n - 1, len(P)):
        if all(ok[i - n + 1:i + 1]) and all(same(A[i - n + 1], a, dom) for a in A[i - n + 2:i + 1]): return P[i]["pos"] + step

def score(m, d):
    T, A = traces(m, d), read_trials(m, d, "dynasor")
    return {e: {k: leave_at(t, stop(A.get(k, []), n, step, t["domain"])) for k, t in T.items()} for e, (n, step) in EFFORT.items()}

if __name__ == "__main__":
    if sys.argv[1] == "score": P = previous("compare_official_frozen.json"); report("dynasor", "mid", score, lambda m, d: {e: (v["cot"], v["acc"]) for e in EFFORT for v in [P.get(f"{m}|{d}", {}).get("methods", {}).get(f"Dynasor {e}")] if v})
    else: print(settings()) if sys.argv[1] == "settings" else generate(sys.argv[2])
