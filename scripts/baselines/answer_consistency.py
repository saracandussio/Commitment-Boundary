"""Answer Consistency (Liu & Wang, EMNLP 2025; code: github.com/launchnlp/reasoning_earlystop, commit 0ff8381, cloned in ~/reasoning_earlystop).
Stops when k consecutive sentences give the same partial answer; the authors use k = 10 (App. A.4) and try 2-30 (App. A.5.2).

  python scripts/baselines/answer_consistency.py prepare  MODEL   CPU  sentences (NLTK, their code) of our traces
  python scripts/baselines/answer_consistency.py generate MODEL   GPU  partial answer after every sentence (vLLM, their closing string and parser)
  python scripts/baselines/answer_consistency.py score            CPU  their stopping code, our correctness check

Ours: prompts and traces, thinking delimiters of each model, the final correctness check. prepare and generate also feed learn_to_stop.py."""
import json, sys, tempfile
from collections import defaultdict
from common import *

KS, MAX_TOKENS, MAX_LEN, CHUNK = (2, 5, 10, 15, 20, 25, 30), 10000, 32768, 20000

def cumulative_sentences_from_text(text, sent_tokenize):   # verbatim: collect_partial_reasoning_res.py (returns end offsets too)
    sentences = sent_tokenize(text)
    cumulative, ends = [], []
    end = 0
    for sentence in sentences:
        idx = text.find(sentence, end)
        if idx == -1:
            raise ValueError(f"Unable to find sentence: {sentence}")
        end = idx + len(sentence)
        cumulative.append(text[:end].strip())
        ends.append(end)
    return cumulative, ends

def splitter():
    import nltk
    try: nltk.sent_tokenize("A. B.")
    except LookupError: nltk.download("punkt"); nltk.download("punkt_tab")
    return nltk.sent_tokenize

def sentences(tok, split, qid, index, question, ids, a, b):   # one trace whose reasoning is ids[a:b] -> (trace, its sentences)
    reasoning = tok.decode(ids[a:b], skip_special_tokens=False).strip()
    if not reasoning: return None, []
    partials, ends = cumulative_sentences_from_text(reasoning, split); enc = tok("\n" + reasoning, add_special_tokens=False, return_offsets_mapping=True); offs = enc["offset_mapping"]; key = f"q{qid:04d}_t{index}"
    return ({"key": key, "question_id": qid, "trace_index": index, "question": question, "prompt_ids": ids[:a], "body_ids": enc["input_ids"], "n_body_tokens": len(enc["input_ids"])},
            [{"question": question, "trace_key": key, "question_id": qid, "trace_index": index, "step": s, "partial_reasoning": p, "last_body_token": max(j for j, (x, _) in enumerate(offs) if x < e + 1)} for s, (p, e) in enumerate(zip(partials, ends))])   # +1: leading "\n"

def prepare(m):
    from transformers import AutoTokenizer
    tok, split = AutoTokenizer.from_pretrained(HF[m], trust_remote_code=True), splitter()
    for d in DATASETS:
        out = liu_wang_dir(m, d)
        if (out / "traces.jsonl").exists(): print(m, d, "already done"); continue
        prefixes, rows = [], []
        for f in sorted(glob.glob(f"{attr_dir(m, d)}/question_[0-9]*.json")):
            if f.endswith(("_eval.json", "_split.json")): continue
            q = json.load(open(f))
            for tr in q.get("traces", []):
                spans = tr.get("sentence_spans") or []
                if tr.get("skipped") or not spans: continue
                row, pre = sentences(tok, split, int(q["question_id"]), int(tr["trace_index"]), q["input_text"], tr["full_ids"], int(spans[0]["start_pos"]), int(spans[-1]["end_pos"]))
                if row: rows.append(row); prefixes += pre
        if d == "MATH-500":   # Learn-to-Stop trains on the questions the probe is trained on
            sp = json.load(open(f"{R}/{m}/math-500/{S}/question_split.json")); out.mkdir(parents=True, exist_ok=True); qids = {t["question_id"] for t in rows}
            json.dump({k: sorted(set(sp[v]) & qids) for k, v in (("train", "probe_train"), ("val", "probe_val"), ("eval", "eval"))}, open(out / "lstm_split.json", "w"), indent=1)
        write_jsonl(out / "prefixes.jsonl", prefixes); write_jsonl(out / "traces.jsonl", rows); print(f"{m} {d}: {len(rows)} traces, {len(prefixes)} sentences", flush=True)

def generate(m, folders=None):   # partial answer after every sentence, for the folders that do not have them yet
    todo = [f for f in (folders or [liu_wang_dir(m, d) for d in DATASETS]) if not (f / "partial_results.jsonl").exists()]
    if not todo: print(m, "already done"); return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    parser = official("reasoning_earlystop", "math_util"); sys.path.insert(0, str(REPO)); from attributions.utils import get_thinking_tokens
    tok = AutoTokenizer.from_pretrained(HF[m], trust_remote_code=True); think = get_thinking_tokens(HF[m])
    close = list(think.get("end_token_ids") or tok.encode(think["end_token"], add_special_tokens=False)) + tok.encode("\n\\boxed", add_special_tokens=False)
    llm = LLM(model=HF[m], trust_remote_code=True, dtype="auto", enable_prefix_caching=True, max_model_len=MAX_LEN, gpu_memory_utilization=0.9)
    from itertools import islice
    for out in todo:   # CHUNK sentences at a time: the text up to every sentence does not fit in memory; finished chunks are kept if the job stops
        prompt = {t["key"]: t["prompt_ids"] for t in stream_jsonl(out / "traces.jsonl")}; stream, parts, n = stream_jsonl(out / "prefixes.jsonl"), [], 0
        while rows := list(islice(stream, CHUNK)):
            part = out / f"partial_results.{len(parts):04d}.part"; parts.append(part); n += len(rows)
            if part.exists(): continue
            ids = [prompt[p["trace_key"]] + tok.encode("\n" + p["partial_reasoning"] + "\n", add_special_tokens=False) + close for p in rows]
            res = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], [SamplingParams(temperature=0.0, presence_penalty=1.0, stop=["\n"], include_stop_str_in_output=True, max_tokens=max(1, min(MAX_TOKENS, MAX_LEN - len(i)))) for i in ids])
            for p, o in zip(rows, res): p["generated_text"] = "\\boxed" + o.outputs[0].text; p["answer"] = parser.my_answer_extraction(p["generated_text"])
            write_jsonl(part, rows); print(f"RESULT {m} {out.name}: {n} partial answers so far", flush=True)
        with open(out / "partial_results.tmp", "w") as w:
            for part in parts:
                with open(part) as f: w.writelines(f)
        os.replace(out / "partial_results.tmp", out / "partial_results.jsonl"); [part.unlink() for part in parts]; print(f"RESULT {m} {out.name}: {n} partial answers", flush=True)

def score(m, d):
    process_file = official("reasoning_earlystop", "early_stopping_via_consistency").process_file
    T, dd, V, res = traces(m, d), liu_wang_dir(m, d), defaultdict(list), {}; body = {t["key"]: t["n_body_tokens"] for t in stream_jsonl(dd / "traces.jsonl")}
    for r in stream_jsonl(dd / "partial_results.jsonl"):
        if r["trace_key"] in T: V[r["trace_key"]].append((r["step"], r["answer"], (r["last_body_token"] + 1) / body[r["trace_key"]]))
    for v in V.values(): v.sort()
    with tempfile.TemporaryDirectory() as tmp:
        write_jsonl(f"{tmp}/in", [{"question": k, "answer": a, "step": i} for k, v in V.items() for i, (_, a, _) in enumerate(v)])
        for n in KS:
            process_file(f"{tmp}/in", f"{tmp}/out", threshold=n)
            res[f"k={n}"] = {r["question"]: (V[r["question"]][r["step"]][2], same(T[r["question"]]["gt"], str(r["answer"] or ""), T[r["question"]]["domain"])) for r in read_jsonl(f"{tmp}/out")}
    return res

if __name__ == "__main__":
    if sys.argv[1] == "score": P = previous("liu_wang_tau99.json"); report("answer_consistency", "k=10", score, lambda m, d: {f"k={k}": v for k, v in P.get(f"{m}|{d}", {}).get("consistency", {}).items()})
    else: {"prepare": prepare, "generate": generate}[sys.argv[1]](sys.argv[2])
