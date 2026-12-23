#!/usr/bin/env python3
"""
Answer Convergence baselines (Liu & Wang, EMNLP 2025) on OUR reasoning traces, following the
official code: https://github.com/launchnlp/reasoning_earlystop  (pass a local clone as --ref_repo).

What is taken from the official code
  segmentation   collect_partial_reasoning_res.py: reasoning = text between think tags, .strip();
                 nltk.sent_tokenize; cumulative prefixes text[:end].strip()
  closing        same file: "<think>\\n{partial}\\n</think>\\n\\boxed", greedy (temperature 0),
                 presence_penalty=1.0, max_tokens=10000, stop right after the first "\\n";
                 answer = math_util.my_answer_extraction("\\boxed" + generation)
  judge          get_accuracy_label.py, run AS IS (subprocess) against a vLLM OpenAI server
                 serving Qwen/Qwen2.5-32B-Instruct on localhost:8000
  consistency    early_stopping_via_consistency.process_file (imported); launch script uses 10
  labels         get_partial_reasoning_hidden_states.get_labels_by_reverse_search (copied verbatim:
                 that module starts vLLM at import time)
  hidden states  same file: vLLM task="embed", pooling ALL, normalize=False, hidden_states[-1]
                 = final-layer (post final norm) state of the LAST token of
                 "<think>\\n{partial}" (no closing tag)
  LSTM           train_lstm.py main(): LSTMTagger(128), BCELoss, Adam 5e-4, batch 16, 200 epochs,
                 CosineAnnealingWarmRestarts(20, 2, 1e-6), random 80/20 split, best F1 checkpoint
  stop rule      evaluate_lstm.py: prediction = p >= 0.999 (hard-coded), stop at the 1st positive
                 step (nth=1) else the last step; compression = calculate_compression_rate_per_sequence

Necessary adaptations (state them in the paper)
  * prompts are those of our traces (the CoTs were generated with them), not their
    "Solve the following math problem..." user prompt;
  * "</think>" and "<think>" are replaced by each model's own thinking delimiters
    (attributions.utils.get_thinking_tokens): gpt-oss and gemma have no <think> tags;
  * vLLM V1 has no per-request logits processors: their "force EOS after a token containing \\n" is
    implemented as stop=["\\n"], include_stop_str_in_output=True;
  * hidden states come from one HF forward over the whole trace, read at each prefix's last token
    (causal model: identical to embedding each prefix separately, up to tokenizer merges at the cut);
  * per-dataset train/eval: MATH-500 uses our probe_train / eval split; OOD datasets get a seeded
    70/30 question split (they had separate train/eval files). The MATH-500 LSTM is also evaluated
    on every OOD eval split (transfer).

Pipeline (run in this order)
  prepare      CPU   tokenize traces, NLTK prefixes, GT files
  generate     GPU   per-prefix forced answers with vLLM            (one model per job)
  judge        GPU   their judge (needs the Qwen2.5-32B vLLM server up, see --help)
  consistency  CPU   Answer Consistency
  extract      GPU   final-layer hidden states per prefix            (one model per job)
  lstm         GPU   Learn-to-Stop per dataset + MATH-500 transfer
"""

import argparse
import contextlib
import csv
import io
import json
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = "/share/ai-lab/scandussio/neurohike_outputs_new"
SUB = "contribution_graphs/sentence_causal/boxed"
RUNS = {  # folder -> (HF id, [ID dataset, OOD datasets...])
    "gpt-oss-20b": ("openai/gpt-oss-20b", ["MATH-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]),
    "gemma-4-26B-A4B-it": ("google/gemma-4-26B-A4B-it", ["math-500", "aime2025", "ZebraLogic", "GPQA-Diamond"]),
    "Qwen3-14B": ("Qwen/Qwen3-14B", ["math-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]),
    "Phi-4-reasoning-plus": ("microsoft/Phi-4-reasoning-plus", ["math-500", "AIME2025", "ZebraLogic", "GPQA-Diamond"]),
}
MAX_TOKENS = 10000          # collect_partial_reasoning_res.py
TAU_CODE = 0.999            # evaluate_lstm.py
OOD_TRAIN_FRAC = 0.7


def official(ref_repo, *names):
    sys.path.insert(0, str(Path(ref_repo) / "src"))
    return [__import__(n) for n in names]


def cb_repo():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from attributions.utils import get_thinking_tokens
    return get_thinking_tokens


def ddir(out, model, ds):
    p = Path(out) / model / ds
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================================ prepare (CPU)
def get_labels_by_reverse_search(answer_list):
    """Verbatim: src/get_partial_reasoning_hidden_states.py."""
    label_list = []
    cur_answer = ""
    for answer in reversed(answer_list):
        if cur_answer == "":
            cur_answer = answer
            label_list.append(1)
        else:
            if answer == cur_answer:
                label_list.append(1)
            else:
                label_list.append(0)
                break
    for i in range(len(answer_list) - len(label_list)):
        label_list.append(0)
    assert len(label_list) == len(answer_list)
    return list(reversed(label_list))


def cumulative_sentences_from_text(text, sent_tokenize):
    """Verbatim: src/collect_partial_reasoning_res.py (returns end offsets too)."""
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


def run_prepare(args):
    import nltk
    from transformers import AutoTokenizer
    try:
        nltk.sent_tokenize("A. B.")
    except LookupError:
        nltk.download("punkt"); nltk.download("punkt_tab")
    for model in args.models:
        tok = AutoTokenizer.from_pretrained(RUNS[model][0], trust_remote_code=True)
        split = json.load(open(f"{ROOT}/{model}/math-500/{SUB}/question_split.json"))
        for i, ds in enumerate(RUNS[model][1]):
            files = sorted(f for f in Path(f"{ROOT}/{model}/{ds}/{SUB}").glob("question_*.json")
                           if not f.name.endswith(("_eval.json", "_split.json")))
            if not files:
                continue
            prefixes, traces, gt = [], [], {}
            for f in files:
                q = json.load(open(f))
                qid, qtext = int(q["question_id"]), q["input_text"]
                gt[qtext] = str(q["GT_answer"])
                for tr in q.get("traces", []):
                    spans = tr.get("sentence_spans") or []
                    if tr.get("skipped") or not spans:
                        continue
                    cot_start, cot_end = int(spans[0]["start_pos"]), int(spans[-1]["end_pos"])
                    reasoning = tok.decode(tr["full_ids"][cot_start:cot_end], skip_special_tokens=False).strip()
                    if not reasoning:
                        continue
                    partials, ends = cumulative_sentences_from_text(reasoning, nltk.sent_tokenize)
                    body = "\n" + reasoning                           # "<think>\n" + reasoning
                    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
                    offs = enc["offset_mapping"]
                    key = f"q{qid:04d}_t{int(tr['trace_index'])}"
                    traces.append({"key": key, "question_id": qid, "trace_index": int(tr["trace_index"]),
                                   "question": qtext, "prompt_ids": tr["full_ids"][:cot_start],
                                   "body_ids": enc["input_ids"], "n_body_tokens": len(enc["input_ids"])})
                    for s, (p, e) in enumerate(zip(partials, ends)):
                        last = max(j for j, (a, b) in enumerate(offs) if a < e + 1)   # +1: leading "\n"
                        prefixes.append({"question": qtext, "trace_key": key, "question_id": qid,
                                         "trace_index": int(tr["trace_index"]), "step": s,
                                         "partial_reasoning": p, "last_body_token": last})
            d = ddir(args.out_dir, model, ds)
            write_jsonl(d / "prefixes.jsonl", prefixes)
            write_jsonl(d / "traces.jsonl", traces)
            write_jsonl(d / "gt.jsonl", [{"question": k, "answer": v} for k, v in gt.items()])
            # question-level split for per-dataset LSTM
            qids = sorted({t["question_id"] for t in traces})
            if i == 0:
                sp = {"train": sorted(set(split["probe_train"]) & set(qids)),
                      "val": sorted(set(split["probe_val"]) & set(qids)),
                      "eval": sorted(set(split["eval"]) & set(qids))}
            else:
                rnd = random.Random(args.seed); sh = qids[:]; rnd.shuffle(sh)
                n_tr = int(round(OOD_TRAIN_FRAC * len(sh)))
                sp = {"train": sorted(sh[:n_tr]), "val": [], "eval": sorted(sh[n_tr:])}
            json.dump(sp, open(d / "lstm_split.json", "w"), indent=1)
            print(f"{model:<22}{ds:<14} {len(traces):>5} traces, {len(prefixes):>7} prefixes, "
                  f"split train/val/eval = {len(sp['train'])}/{len(sp['val'])}/{len(sp['eval'])} questions")


# ============================================================================ generate (GPU, vLLM)
def run_generate(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    (math_util,) = official(args.ref_repo, "math_util")
    get_thinking_tokens = cb_repo()
    model = args.models[0]
    hf = RUNS[model][0]
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    think = get_thinking_tokens(hf)
    end_ids = think.get("end_token_ids") or tok.encode(think["end_token"], add_special_tokens=False)
    llm = LLM(model=hf, trust_remote_code=True, dtype="auto", enable_prefix_caching=True,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.9)
    for ds in RUNS[model][1]:
        d = Path(args.out_dir) / model / ds
        if not (d / "prefixes.jsonl").exists():
            continue
        traces = {t["key"]: t for t in read_jsonl(d / "traces.jsonl")}
        prefixes = read_jsonl(d / "prefixes.jsonl")
        prompts, params = [], []
        for p in prefixes:
            t = traces[p["trace_key"]]
            ids = (t["prompt_ids"] + tok.encode("\n" + p["partial_reasoning"] + "\n", add_special_tokens=False)
                   + list(end_ids) + tok.encode("\n\\boxed", add_special_tokens=False))
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(temperature=0.0, presence_penalty=1.0, stop=["\n"],
                                         include_stop_str_in_output=True,
                                         max_tokens=max(1, min(MAX_TOKENS, args.max_model_len - len(ids)))))
        print(f"{model} {ds}: generating {len(prompts)} prefixes")
        outs = llm.generate(prompts, params)
        rows = []
        for p, o in zip(prefixes, outs):
            text = "\\boxed" + o.outputs[0].text
            rows.append({**p, "answer": math_util.my_answer_extraction(text), "generated_text": text})
        write_jsonl(d / "partial_results.jsonl", rows)


# ============================================================================ judge (official script)
def run_judge(args):
    script = Path(args.ref_repo) / "src" / "get_accuracy_label.py"
    for model in args.models:
        for ds in RUNS[model][1]:
            d = (Path(args.out_dir) / model / ds).resolve()   # absolute: subprocess runs with cwd=their src/
            if not (d / "partial_results.jsonl").exists() or (d / "judged.jsonl").exists():
                continue
            print(f"judging {model} {ds}")
            subprocess.run([sys.executable, str(script), str(d / "partial_results.jsonl"), str(d / "gt.jsonl"),
                            str(d / "judged.jsonl")], cwd=script.parent, check=True)


def load_judged(d):
    """-> {trace_key: [rows sorted by step]} with correctness (1/0/-1) from their judge."""
    by = defaultdict(list)
    for r in read_jsonl(d / "judged.jsonl"):
        by[r["trace_key"]].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["step"])
    return by


def saved(trace, row):
    return max(0.0, 1.0 - (row["last_body_token"] + 1) / max(trace["n_body_tokens"], 1))


# ============================================================================ consistency (CPU)
def run_consistency(args):
    (esc,) = official(args.ref_repo, "early_stopping_via_consistency")
    rows = []
    for model in args.models:
        for ds in RUNS[model][1]:
            d = Path(args.out_dir) / model / ds
            if not (d / "judged.jsonl").exists():
                continue
            judged = load_judged(d)
            traces = {t["key"]: t for t in read_jsonl(d / "traces.jsonl")}
            sp = json.load(open(d / "lstm_split.json"))
            for subset in (["eval", "all"] if sp["val"] or sp["train"] else ["all"]):
                keep = set(sp["eval"]) if subset == "eval" else None
                keys = [k for k in judged if keep is None or traces[k]["question_id"] in keep]
                with tempfile.TemporaryDirectory() as tmp:
                    inp = Path(tmp) / "in.jsonl"
                    write_jsonl(inp, [{"question": k, "answer": r["answer"], "step": r["step"]}
                                      for k in keys for r in judged[k]])
                    for thr in args.thresholds:
                        outp = Path(tmp) / f"o{thr}.jsonl"
                        esc.process_file(str(inp), str(outp), threshold=thr)
                        chosen = {r["question"]: r["step"] for r in read_jsonl(outp)}
                        ev = [(judged[k][chosen[k]], judged[k][-1], traces[k]) for k in keys]
                        ev = [e for e in ev if e[0]["correctness"] in (0, 1) and e[1]["correctness"] in (0, 1)]
                        n = len(ev)
                        if not n:
                            continue
                        r = {"model": model, "dataset": ds, "subset": subset, "method": f"answer_consistency_k{thr}",
                             "n_traces": n, "n_questions": len({e[2]["question_id"] for e in ev}),
                             "acc_last_step": sum(e[1]["correctness"] for e in ev) / n,
                             "acc_exit": sum(e[0]["correctness"] for e in ev) / n,
                             "saved_mean": sum(saved(e[2], e[0]) for e in ev) / n}
                        rows.append(r)
                        print(f"{model:<22}{ds:<14}{subset:<5} k={thr:<3} n={n:<5} last {r['acc_last_step']:6.1%} | "
                              f"exit {r['acc_exit']:6.1%} | saved {r['saved_mean']:6.1%}")
    write_csv(Path(args.out_dir) / "answer_consistency_summary.csv", rows)


# ============================================================================ extract (GPU, HF)
def run_extract(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    model = args.models[0]
    hf = RUNS[model][0]
    cfg = AutoConfig.from_pretrained(hf, trust_remote_code=True)
    if getattr(cfg, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
        from transformers import AutoModelForImageTextToText as Auto
    else:
        Auto = AutoModelForCausalLM
    net = Auto.from_pretrained(hf, dtype=torch.bfloat16, device_map=args.device_map, trust_remote_code=True).eval()
    dev = next(net.parameters()).device
    for ds in RUNS[model][1]:
        d = Path(args.out_dir) / model / ds
        if not (d / "prefixes.jsonl").exists():
            continue
        pos = defaultdict(list)
        for p in read_jsonl(d / "prefixes.jsonl"):
            pos[p["trace_key"]].append((p["step"], p["last_body_token"]))
        store, skipped = {}, 0
        for j, t in enumerate(read_jsonl(d / "traces.jsonl")):
            steps = sorted(pos[t["key"]])
            ids = torch.tensor([t["prompt_ids"] + t["body_ids"]], device=dev)
            try:
                with torch.no_grad():
                    h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0]   # post final norm
                idx = [len(t["prompt_ids"]) + b for _, b in steps]
                store[t["key"]] = h[idx].to(torch.float16).cpu()
            except torch.cuda.OutOfMemoryError:
                skipped += 1
            del ids
            torch.cuda.empty_cache()
            if (j + 1) % 200 == 0:
                print(f"  {ds}: {j + 1} traces")
        torch.save(store, d / "hidden_states.pt")
        print(f"{model} {ds}: {len(store)} traces saved, {skipped} skipped (OOM)")


# ============================================================================ Learn-to-Stop
def run_lstm(args):
    import torch
    from torch.utils.data import DataLoader, random_split
    tl, el = official(args.ref_repo, "train_lstm", "evaluate_lstm")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    def load(model, ds):
        d = Path(args.out_dir) / model / ds
        if not ((d / "judged.jsonl").exists() and (d / "hidden_states.pt").exists()):
            return None
        hs = torch.load(d / "hidden_states.pt")
        judged = load_judged(d)
        traces = {t["key"]: t for t in read_jsonl(d / "traces.jsonl")}
        recs = []
        for k, steps in judged.items():
            if k not in hs or hs[k].shape[0] != len(steps):
                continue
            recs.append({"key": k, "question_id": traces[k]["question_id"], "trace": traces[k], "steps": steps,
                         "h": hs[k], "labels": get_labels_by_reverse_search([r["answer"].strip() for r in steps])})
        return recs, json.load(open(d / "lstm_split.json"))

    def train(model, ds, recs, sp):
        ckpt = Path(args.out_dir) / model / ds / "lstm_ckpt.pth"
        tr = [r for r in recs if r["question_id"] in set(sp["train"])]
        with tempfile.TemporaryDirectory() as tmp:
            inp, lab = Path(tmp) / "h.pt", Path(tmp) / "l.pt"
            torch.save([v for r in tr for v in r["h"]], inp)
            torch.save([r["labels"] for r in tr], lab)
            dataset = tl.SequenceDataset(str(inp), str(lab))
        net = tl.LSTMTagger(input_dim=dataset.sequences[0][0].shape[1]).to(device)
        if not ckpt.exists():
            torch.manual_seed(args.seed)
            eval_size = int(len(dataset) * 0.2)
            tr_ds, ev_ds = random_split(dataset, [len(dataset) - eval_size, eval_size])
            opt = torch.optim.Adam(net.parameters(), lr=0.0005)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-6)
            print(f"[{model} {ds}] training LSTM on {len(dataset)} sequences")
            tl.train_lstm_model(net, DataLoader(tr_ds, batch_size=16, shuffle=True, collate_fn=tl.collate_fn),
                                DataLoader(ev_ds, batch_size=16, shuffle=False, collate_fn=tl.collate_fn),
                                torch.nn.BCELoss(), opt, sched, device, args.lstm_epochs, eval_interval=10,
                                ckpt_name=str(ckpt))
        st = torch.load(ckpt, map_location=device)
        net.load_state_dict(st["model_state_dict"] if "epoch" in st else st)
        return net.eval()

    def evaluate(net, model, train_ds, ds, recs, subset_qids, subset_name):
        recs = [r for r in recs if r["question_id"] in subset_qids]
        if not recs:
            return
        with torch.no_grad():
            probs = [net(r["h"].float().unsqueeze(0).to(device), torch.tensor([r["h"].shape[0]]))[0, :, 0].cpu().tolist()
                     for r in recs]
        for tau in args.taus:
            ev, preds_flat, seqs = [], [], []
            for r, p in zip(recs, probs):
                preds = [int(v >= tau) for v in p]
                stop = next((i for i, v in enumerate(preds) if v == 1), len(preds) - 1)   # nth = 1
                if r["steps"][stop]["correctness"] in (0, 1) and r["steps"][-1]["correctness"] in (0, 1):
                    ev.append((r["steps"][stop], r["steps"][-1], r["trace"]))
                preds_flat += preds
                seqs.append((r["h"], torch.tensor(r["labels"]).unsqueeze(1)))
            with contextlib.redirect_stdout(io.StringIO()):
                comp = el.calculate_compression_rate_per_sequence(preds_flat, seqs, nth=1)
            n = len(ev)
            if not n:
                continue
            row = {"model": model, "dataset": ds, "subset": subset_name, "method": f"learn_to_stop_tau{tau}",
                   "lstm_trained_on": train_ds, "n_traces": n, "n_questions": len({e[2]["question_id"] for e in ev}),
                   "acc_last_step": sum(e[1]["correctness"] for e in ev) / n,
                   "acc_exit": sum(e[0]["correctness"] for e in ev) / n,
                   "saved_mean": sum(saved(e[2], e[0]) for e in ev) / n, "official_compression_rate": comp}
            rows.append(row)
            print(f"{model:<22}{ds:<14}{subset_name:<5} LSTM[{train_ds}] tau={tau:<6} n={n:<5} last {row['acc_last_step']:6.1%} "
                  f"| exit {row['acc_exit']:6.1%} | saved {row['saved_mean']:6.1%} | their compression {comp:6.1%}")

    for model in args.models:
        dss = RUNS[model][1]
        math_net = None
        for i, ds in enumerate(dss):
            got = load(model, ds)
            if got is None:
                print(f"[{model} {ds}] missing judged.jsonl or hidden_states.pt, skip")
                continue
            recs, sp = got
            net = train(model, ds, recs, sp)
            if i == 0:
                math_net = net
                evaluate(net, model, ds, ds, recs, set(sp["val"]), "val")
            evaluate(net, model, ds, ds, recs, set(sp["eval"]), "eval")
            if i > 0 and math_net is not None:                                # transfer from MATH-500
                evaluate(math_net, model, dss[0], ds, recs, set(sp["eval"]), "eval")
                # the MATH-500 LSTM never saw this dataset: all of its questions are held out
                evaluate(math_net, model, dss[0], ds, recs, {r["question_id"] for r in recs}, "all")
    write_csv(Path(args.out_dir) / "learn_to_stop_summary.csv", rows)


def write_csv(path, rows):
    if not rows:
        print("no rows"); return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"-> {path}")


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "generate", "judge", "consistency", "extract", "lstm"])
    ap.add_argument("--ref_repo", required=True, help="clone of github.com/launchnlp/reasoning_earlystop")
    ap.add_argument("--root", default=None, help=f"attribution root (default {ROOT})")
    ap.add_argument("--models", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--out_dir", default="answer_convergence_out")
    ap.add_argument("--thresholds", type=int, nargs="+", default=[10, 2, 3, 5], help="their launch script: 10")
    ap.add_argument("--taus", type=float, nargs="+", default=[TAU_CODE, 0.5, 0.9, 0.99, 0.995],
                    help="their code: 0.999; paper A.4: 0.99 (GSM8K, MATH), 0.5 (NQ, GPQA)")
    ap.add_argument("--lstm_epochs", type=int, default=200, help="their train_lstm.py: 200")
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--seed", type=int, default=0, help="OOD question split and LSTM 80/20 split")
    args = ap.parse_args()
    if args.root:
        ROOT = args.root
    if args.command in ("generate", "extract") and len(args.models) != 1:
        ap.error(f"{args.command}: pass exactly one --models")
    {"prepare": run_prepare, "generate": run_generate, "judge": run_judge, "consistency": run_consistency,
     "extract": run_extract, "lstm": run_lstm}[args.command](args)


if __name__ == "__main__":
    main()
