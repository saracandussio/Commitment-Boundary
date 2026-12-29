"""Learn-to-Stop (Liu & Wang, EMNLP 2025; code: github.com/launchnlp/reasoning_earlystop, commit 0ff8381, cloned in ~/reasoning_earlystop).
An LSTM on the hidden state of every sentence, trained with their code on their labels (when the partial answer stops changing); stops at the first p >= tau.
Two versions:  "same dataset"  trained where it is tested, as in their paper: MATH-500 (tau .99) and GPQA-Diamond (tau .5), thresholds of App. A.4
               "from MATH"     trained on MATH-500 and applied as is, with its own threshold (tau .99)
As in their paper, training uses every trace, also those answerable without reasoning and those too long for the attribution step. It is evaluated on the traces of
the probe. The versions called "filtered" are trained only on the traces used for the probe (control).

  python scripts/baselines/learn_to_stop.py extra    MODEL    CPU  training traces that the probe does not use
  python scripts/baselines/learn_to_stop.py generate MODEL    GPU  their partial answers
  python scripts/baselines/learn_to_stop.py extract  MODEL    GPU  hidden states
  python scripts/baselines/learn_to_stop.py train    MODEL    GPU  LSTMs and stop probabilities (add "filtered" for the control)
  python scripts/baselines/learn_to_stop.py score             CPU  our correctness check
  python scripts/baselines/learn_to_stop.py tune              CPU  threshold chosen like the one of the probe: 3 questions, same rule, same draws
  python scripts/baselines/learn_to_stop.py transfer          CPU  threshold tuned on MATH-500 and applied to the other datasets
Finished steps are skipped. The traces of the probe come from answer_consistency.py (prepare, generate).

Ours: training on the MATH-500 questions of the probe; on GPQA-Diamond their 80/20 split is rotated over 5 folds, so no trace is scored by an LSTM that saw its question."""
import json, random, sys, tempfile
from collections import Counter, defaultdict
from common import *

NTH, FOLDS, EPOCHS = (1, 2, 5, 10), 5, int(os.environ.get("EPOCHS", 200))
EXTRA = lambda m, d: Path(f"{B}/learn_to_stop_all/{m}/{d}")
PROBS = {("math", "filtered"): lambda m, d: f"{B}/l2s_math_transfer/{m}/{d}.jsonl", ("gpqa", "filtered"): lambda m, d: f"{B}/l2s_gpqa_indist/{m}.jsonl",
         ("math", "all"): lambda m, d: f"{B}/learn_to_stop_all/{m}/from_MATH-500_to_{d}.jsonl", ("gpqa", "all"): lambda m, d: f"{B}/learn_to_stop_all/{m}/same_dataset_GPQA-Diamond.jsonl"}

def get_labels_by_reverse_search(answer_list):   # verbatim: get_partial_reasoning_hidden_states.py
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

def extra(m):
    """Traces of the training questions that the probe does not use, read from the original generations with the same cut as the attribution step."""
    from transformers import AutoTokenizer
    import answer_consistency as AC; sys.path.insert(0, str(REPO)); from attributions.shared.sentence import split_sentences_from_token_ids; from attributions.utils import get_thinking_tokens
    tok, split, think = AutoTokenizer.from_pretrained(HF[m], trust_remote_code=True), AC.splitter(), get_thinking_tokens(HF[m])
    start, end = (list(think.get(f"{x}_token_ids") or tok.encode(think[f"{x}_token"], add_special_tokens=False)) for x in ("start", "end"))
    def cut(q, i):   # as in vllm_sentence_causal.py: all token ids, first and last position of the reasoning
        t = q["traces_tokens"][i]; e = next((k for k in range(len(t) - len(end) + 1) if t[k:k + len(end)] == end), None)
        if e is None: return None
        s = len(start) if start and t[:len(start)] == start else 0; sp = split_sentences_from_token_ids(tok, t[s:e], offset=len(q["prompt_tokens"]) + s)
        return (q["prompt_tokens"] + t[:e], sp[0].start_pos, sp[-1].end_pos) if sp else None
    for d in ("MATH-500", "GPQA-Diamond"):
        if (EXTRA(m, d) / "prefixes.jsonl").exists(): print(m, d, "already done"); continue
        src = json.load(open(f"{B}/NeuroHike/data/{d}/{m}_teacher_traces.json")); have = {t["key"] for t in stream_jsonl(liu_wang_dir(m, d) / "traces.jsonl")}
        qs = sorted(json.load(open(f"{R}/{m}/math-500/{S}/question_split.json"))["probe_train"]) if d == "MATH-500" else range(len(src))
        known, checked, wrong, rows, prefixes, C = {}, 0, 0, [], [], Counter()
        for q in qs:
            f = f"{attr_dir(m, d)}/question_{q:04d}.json"
            if not os.path.exists(f): continue
            T = json.load(open(f))["traces"]; known[q] = [t["trace_index"] for t in T]
            t = next((t for t in T if not t.get("skipped") and t.get("sentence_spans")), None)
            if t:   # the original generations must be the ones the attribution step used
                c = cut(src[q], t["trace_index"]); a, b = int(t["sentence_spans"][0]["start_pos"]), int(t["sentence_spans"][-1]["end_pos"]); checked += 1; wrong += c is None or (c[1], c[2]) != (a, b) or c[0][:b] != t["full_ids"][:b]
        print(f"CHECK {m} {d}: {checked} traces compared with the attribution files, {wrong} different", flush=True); assert checked and not wrong, "the original traces do not match: stop"
        per_question = Counter(map(len, known.values())).most_common(1)[0][0]   # questions without attribution file get as many traces as the others
        for q in qs:
            for i in known.get(q, range(min(per_question, len(src[q]["traces_tokens"])))):
                if f"q{q:04d}_t{i}" in have: C["already there"] += 1; continue
                c = cut(src[q], i) if 0 <= i < len(src[q]["traces_tokens"]) else None
                if c is None: C["reasoning not finished"] += 1; continue
                if c[2] + 64 > AC.MAX_LEN: C["longer than the context"] += 1; continue
                row, pre = AC.sentences(tok, split, q, i, src[q]["input_text"], c[0], c[1], c[2])
                if row: rows.append(row); prefixes += pre; C["added"] += 1
        write_jsonl(EXTRA(m, d) / "traces.jsonl", rows); write_jsonl(EXTRA(m, d) / "prefixes.jsonl", prefixes)
        print(f"RESULT {m} {d}: {len(qs)} training questions, {len(prefixes)} new sentences | " + ", ".join(f"{k}: {v}" for k, v in C.items()), flush=True)

def extract(m):
    folders = [liu_wang_dir(m, d) for d in DATASETS] + [EXTRA(m, d) for d in ("MATH-500", "GPQA-Diamond")]
    todo = [f for f in folders if (f / "prefixes.jsonl").exists() and not (f / "hidden_states.pt").exists()]
    if not todo: print(m, "already done"); return
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    Auto = AutoModelForCausalLM
    if getattr(AutoConfig.from_pretrained(HF[m], trust_remote_code=True), "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES: from transformers import AutoModelForImageTextToText as Auto
    net = Auto.from_pretrained(HF[m], dtype=torch.bfloat16, device_map="auto", trust_remote_code=True).eval(); dev = next(net.parameters()).device
    for dd in todo:
        pos, store, skipped = defaultdict(list), {}, 0
        for p in stream_jsonl(dd / "prefixes.jsonl"): pos[p["trace_key"]].append((p["step"], p["last_body_token"]))
        for t in stream_jsonl(dd / "traces.jsonl"):
            ids = torch.tensor([t["prompt_ids"] + t["body_ids"]], device=dev)
            try:
                with torch.no_grad(): h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0]   # after the final norm
                store[t["key"]] = h[[len(t["prompt_ids"]) + b for _, b in sorted(pos[t["key"]])]].to(torch.float16).cpu()
            except torch.cuda.OutOfMemoryError: skipped += 1
            del ids; torch.cuda.empty_cache()
        torch.save(store, dd / "hidden_states.tmp"); os.replace(dd / "hidden_states.tmp", dd / "hidden_states.pt"); print(f"RESULT {m} {dd.name}: {len(store)} traces, {skipped} left out (GPU memory)", flush=True)

def load(dd):
    import torch
    V = defaultdict(list); hs = torch.load(dd / "hidden_states.pt"); body = {t["key"]: t["n_body_tokens"] for t in stream_jsonl(dd / "traces.jsonl")}
    for r in stream_jsonl(dd / "partial_results.jsonl"): V[r["trace_key"]].append({k: r[k] for k in ("step", "answer", "last_body_token", "question_id")})
    for v in V.values(): v.sort(key=lambda r: r["step"])
    return hs, body, {k: v for k, v in V.items() if k in hs and hs[k].shape[0] == len(v)}

def fit(hs, V, keys, ckpt):   # same steps as main() of their train_lstm.py
    import torch
    from torch.utils.data import DataLoader, random_split
    tl = official("reasoning_earlystop", "train_lstm"); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(ckpt):
        with tempfile.TemporaryDirectory() as tmp:
            torch.save([v for k in keys for v in hs[k]], f"{tmp}/h.pt"); torch.save([get_labels_by_reverse_search([r["answer"].strip() for r in V[k]]) for k in keys], f"{tmp}/l.pt")
            data = tl.SequenceDataset(f"{tmp}/h.pt", f"{tmp}/l.pt")
        torch.manual_seed(0); net = tl.LSTMTagger(input_dim=data.sequences[0][0].shape[1]).to(dev); torch.manual_seed(0); n = int(len(data) * .2)
        a, b = random_split(data, [len(data) - n, n]); opt = torch.optim.Adam(net.parameters(), lr=.0005); sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-6)
        tl.train_lstm_model(net, DataLoader(a, batch_size=16, shuffle=True, collate_fn=tl.collate_fn), DataLoader(b, batch_size=16, shuffle=False, collate_fn=tl.collate_fn), torch.nn.BCELoss(), opt, sch, dev, EPOCHS, eval_interval=10, ckpt_name=str(ckpt))
    st = torch.load(ckpt, map_location=dev, weights_only=False); st = st["model_state_dict"] if "epoch" in st else st
    net = tl.LSTMTagger(input_dim=st["lstm.weight_ih_l0"].shape[1]).to(dev); net.load_state_dict(st); return net.eval(), dev

def predict(net, dev, hs, body, V, keys, seen=()):
    import torch
    with torch.no_grad():
        return [{"key": k, "p": net(hs[k].float().unsqueeze(0).to(dev), torch.tensor([len(V[k])]))[0, :, 0].cpu().tolist(), "end": [(r["last_body_token"] + 1) / body[k] for r in V[k]],
                 "answer": [r["answer"] for r in V[k]], "in_train": V[k][0]["question_id"] in seen} for k in keys]

def train(m, version="all"):
    def data(d):   # traces of the probe, and all the traces to train on
        hs, body, V = load(liu_wang_dir(m, d)); mine = list(V)
        if version == "all" and d in ("MATH-500", "GPQA-Diamond"): h, b, v = load(EXTRA(m, d)); assert not set(v) & set(V); hs.update(h); body.update(b); V.update(v)
        return hs, body, V, mine
    if any(not os.path.exists(PROBS["math", version](m, d)) for d in DATASETS):
        hs, body, V, mine = data("MATH-500"); dd = liu_wang_dir(m, "MATH-500"); ckpt = next((dd / c for c in ("lstm_ckpt.pth", "lstm_ckpt_l2s.pth") if (dd / c).exists()), dd / "lstm_ckpt_l2s.pth") if version == "filtered" else EXTRA(m, "MATH-500") / "lstm.pth"
        seen = set(json.load(open(dd / "lstm_split.json"))["train"]) | {V[k][0]["question_id"] for k in set(V) - set(mine)}; keys = [k for k in V if V[k][0]["question_id"] in seen]
        net, dev = fit(hs, V, keys, ckpt); print(f"RESULT {m} MATH-500 ({version}): trained on {len(keys)} traces, {len(seen)} questions", flush=True)
        for d in DATASETS:
            if d != "MATH-500": hs, body, V, mine = data(d)
            write_jsonl(PROBS["math", version](m, d), predict(net, dev, hs, body, V, mine, seen if d == "MATH-500" else ()))
    if not os.path.exists(PROBS["gpqa", version](m, None)):
        hs, body, V, mine = data("GPQA-Diamond"); qid = {k: V[k][0]["question_id"] for k in V}; qs = sorted(set(qid.values())); random.Random(0).shuffle(qs); fold = {q: i % FOLDS for i, q in enumerate(qs)}; rows = []
        for f in range(FOLDS):
            with tempfile.TemporaryDirectory() as tmp: net, dev = fit(hs, V, [k for k in V if fold[qid[k]] != f], f"{tmp}/ck.pth")
            rows += predict(net, dev, hs, body, V, [k for k in mine if fold[qid[k]] == f])
        write_jsonl(PROBS["gpqa", version](m, None), rows); print(f"RESULT {m} GPQA-Diamond ({version}): trained on {len(V)} traces in {FOLDS} folds, {len(rows)} scored", flush=True)
    print(f"RESULT {m} ({version}): done", flush=True)

def score(m, d):
    T, res = traces(m, d), {}
    for version in ("all", "filtered"):
        for name, src, tau in (("same dataset", "math" if d == "MATH-500" else "gpqa", .99 if d == "MATH-500" else .5), ("from MATH", "math", .99)):
            if (name == "same dataset" and d not in ("MATH-500", "GPQA-Diamond")) or (name == "from MATH" and d == "MATH-500"): continue
            f = PROBS[src, version](m, d); label = name + (", filtered" if version == "filtered" else "")
            if not os.path.exists(f): print(f"{m} {d}: '{label}' not ready"); continue
            P = [x for x in read_jsonl(f) if x["key"] in T]; assert not any(x["in_train"] for x in P)
            for n in NTH:
                r = res[f"{label}, n={n}"] = {}
                for x in P:
                    i = ([i for i, p in enumerate(x["p"]) if p >= tau] + [len(x["p"]) - 1] * n)[n - 1]; t = T[x["key"]]; r[x["key"]] = (x["end"][i], same(t["gt"], str(x["answer"][i] or ""), t["domain"]))
    return res

GRID = [round(.5 + .025 * i, 3) for i in range(19)] + [.97, .98, .99, .995, .999, .9995, .9999, .99999, 1.01]   # grid of the probe plus .995 to .99999; 1.01 = never exit
N_CAL, EPS, DRAWS = 3, .05, 1000

def pick(changed, never, qs):   # rule of the probe (evaluate_probe.py): highest savings with at most 5% changed answers and no more misses than p >= .5
    avg = lambda v, t: sum(v[t][q] for q in qs) / len(qs); best = GRID[-1]
    for th in reversed(GRID):
        if avg(changed, th) > EPS: break
        best = th
    ok = [t for t in GRID if avg(never, t) <= avg(never, GRID[0])]
    return best if best in ok else min(ok, key=lambda t: (avg(changed, t), t))

def tune(transfer=False):
    import math
    ours, out, mean = previous("early_exit_final_sweep_k1_nomiss_n3.json"), {}, lambda v: sum(v) / len(v); ci = lambda v: (sorted(v)[int(.025 * (len(v) - 1))], sorted(v)[math.ceil(.975 * (len(v) - 1))])
    name = lambda t: "never" if t > 1 else f"{t:g}"; top = lambda v: Counter(v).most_common(1)[0]
    for m in MODELS:
        math_ths = None
        for d, name_, src in [(d, "from MATH" if d != "MATH-500" else "same dataset", "math") for d in DATASETS] + [("GPQA-Diamond", "same dataset", "gpqa")]:
            f = PROBS[src, "all"](m, d)
            if not os.path.exists(f): print(f"{m:<22}{d:<14} LSTM trained on every trace not ready"); continue
            if transfer and (src == "gpqa"): continue
            P, Q = {x["key"]: x for x in read_jsonl(f)}, {}
            for k, t in traces(m, d).items():   # test traces of the probe, by question
                L = Q.setdefault(t["question"], [])
                if k not in P: continue
                x = P[k]; assert not x["in_train"]; row = {}
                for th in GRID:
                    i = next((i for i, p in enumerate(x["p"]) if p >= th), None); a = str(x["answer"][-1 if i is None else i] or "")
                    row[th] = (x["end"][-1 if i is None else i], same(t["gt"], a, t["domain"]), i is not None and not same(t["full"], a, t["domain"]), i is None)
                L.append(row)
            Q = [Q[q] for q in sorted(Q)]; nq, N = len(Q), [len(v) for v in Q]
            X, Y = ({th: [sum(r[th][i] for r in v) for v in Q] for th in GRID} for i in (0, 1)); changed, never = ({th: [mean([r[th][i] for r in v]) if v else 0 for v in Q] for th in GRID} for i in (2, 3))
            rng, ths, one, boot = random.Random(0), [], [], []
            for j in range(DRAWS):   # same sequence of random draws as evaluate_probe.py, so the 3 calibration questions are the same
                rng.choices(range(nq), k=nq); c = rng.sample(range(nq), N_CAL); rest = [i for i in range(nq) if i not in c]; w = rng.choices(rest, k=len(rest))
                th = math_ths[j] if transfer and d != "MATH-500" else pick(changed, never, c); ths.append(th)
                for qs, o in ((rest, one), (w, boot)): n = sum(N[i] for i in qs); o.append((sum(X[th][i] for i in qs) / n, sum(Y[th][i] for i in qs) / n))
            if d == "MATH-500": math_ths = ths
            t = sorted(ths); (best, cnt), o = top(ths), ours[m][d]; o = o["sweep"]["k1_none"] if d == "MATH-500" else o["calibrated"]["k1"]
            x, y, (lo, hi) = mean([v[0] for v in one]), mean([v[1] for v in one]), ci([v[1] for v in boot]); med, a, b = t[len(t) // 2], t[len(t) // 10], t[9 * len(t) // 10]
            out[f"{m}|{d}|{name_}"] = {"median": med, "p10_p90": [a, b], "counts": {name(k): v for k, v in sorted(Counter(ths).items())}, "cot": x, "acc": y, "acc_ci": [lo, hi], "per_threshold": {name(th): [sum(X[th]) / sum(N), sum(Y[th]) / sum(N)] for th in GRID}}
            print(f"{m:<22}{d:<14}{name_:<13} tau {name(med):>6} [{name(a)}-{name(b)}], most often {name(best)} ({cnt / DRAWS:.0%}) | accuracy {y:.2f} [{lo:.2f}-{hi:.2f}] @{x:.0%} | probe {o['acc']:.2f} @{o['cot']:.0%} | {nq} questions, {sum(N)} traces", flush=True)
    f = f"{OUT}/learn_to_stop_{'transfer' if transfer else 'tuned'}.json"; json.dump(out, open(f, "w"), indent=1); print("tau: median [10th-90th percentile] over 1000 draws of 3 questions; accuracy on the other questions\nsaved " + f)

if __name__ == "__main__":
    if sys.argv[1] == "score":
        P, Q = previous("liu_wang_tau99.json"), previous("liu_wang_indist.json"); g = lambda F, m, d, name: {f"{name}, filtered, n={k}": v for k, v in F.get(f"{m}|{d}", {}).get("learn_to_stop", {}).items()}
        report("learn_to_stop", "n=1", score, lambda m, d: g(P, m, d, "same dataset") if d == "MATH-500" else g(P, m, d, "from MATH") | (g(Q, m, d, "same dataset") if d == "GPQA-Diamond" else {}))
    elif sys.argv[1] in ("tune", "transfer"): tune(sys.argv[1] == "transfer")
    elif sys.argv[1] == "generate": import answer_consistency; answer_consistency.generate(sys.argv[2], [EXTRA(sys.argv[2], d) for d in ("MATH-500", "GPQA-Diamond")])
    elif sys.argv[1] == "train": train(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all")
    else: {"extra": extra, "extract": extract}[sys.argv[1]](sys.argv[2])
