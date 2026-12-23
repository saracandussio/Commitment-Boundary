#!/usr/bin/env python3
"""
Score-only companion to solution_probe_early_exit_exps.py.

Runs the trained three-way probe over every sentence of every trace and records
where the k-consecutive class-2 exit rule fires, WITHOUT any generation
(no full/no-CoT/fixed/early-exit decoding). Cost: one forward pass per trace,
keeping only the probe layer.

Everything is read from the sentence-causal attribution files: the token ids scored are the
attribution's own `full_ids`, i.e. exactly the sequence the sentence spans index into, so no
trace file from data/ is needed and span/activation alignment holds by construction.

Outputs the same per-question schema as the early-exit script
(early_exit_qXXXX.json with scored_sentences + experiments[early_exit_k*].exit_sentence_idx,
plus summary.json with boundary_metrics), so scripts/plot_boundary_gap.py reads it unchanged.
Accuracy / token-savings fields are absent: use the full early-exit script for those.

Example
  python -m attributions.score_probe_firing \
    --model openai/gpt-oss-20b --data_name opencompass/AIME2025 \
    --probe_dir <probe_dir> --probe_layer 23 \
    --attr_dir outputs/gpt-oss-20b/AIME2025/contribution_graphs/sentence_causal/boxed
"""

import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import fire
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attributions.modeling import detect_model_config, load_nnsight_model
from attributions.solution_probe_early_exit_exps import (
    _boundary_metrics_from_results,
    _default_attr_dir,
    _early_exit_name,
    _first_class2_run,
    _load_probe_results,
    _load_split,
    _parse_float_list,
    _parse_int_list,
    _save_json,
    _score_sentences,
    _select_question_ids,
)
from attributions.train_solution_probe import (
    CONTEXT_POLICY,
    SentenceCausalProbe,
    _normalize_optional_positive_int,
    load_solution_attribution_data,
)


def _collect_layer(lm, cfg, tokens: torch.Tensor, layer: int) -> dict:
    """Residual stream of a single decoder block, shaped like collect_residual_stream()[layer]."""
    with torch.no_grad():
        with lm.trace(tokens):
            saved = cfg.get_block(lm, layer).output[0].save()
    value = saved.value if hasattr(saved, "value") else saved
    if value.dim() == 2:
        value = value.unsqueeze(0)
    return {layer: value[0]}


def main(
    model: str,
    data_name: str,
    probe_dir: str,
    probe_layer: int,
    attr_dir: Optional[str] = None,
    attribution_glob: str = "question_*.json",
    eval_question_subset: str = "auto",
    exit_ks: str = "1,2,3,5,10",
    class2_prob_thresholds: Optional[str] = None,
    class2_margin_thresholds: Optional[str] = None,
    max_probe_input_tokens: Optional[int] = None,
    output_dir: Optional[str] = None,
    split_file: Optional[str] = None,
    device: str = "cuda",
    lm_device_map: Optional[str] = None,
    max_questions: Optional[int] = None,
    max_traces_per_question: Optional[int] = None,
    overwrite: bool = False,
):
    max_probe_input_tokens = _normalize_optional_positive_int(max_probe_input_tokens, "max_probe_input_tokens")
    probe_path = Path(probe_dir).resolve()
    attr_path = Path(attr_dir).resolve() if attr_dir else _default_attr_dir(model, data_name).resolve()
    k_values = _parse_int_list(exit_ks) or [1, 2, 5, 10]
    p2_values = list(dict.fromkeys([None] + (_parse_float_list(class2_prob_thresholds) or [])))
    m_values = list(dict.fromkeys([None] + (_parse_float_list(class2_margin_thresholds) or [])))
    variants = [(_early_exit_name(k, p2, m), k, p2, m) for k in k_values for p2 in p2_values for m in m_values]

    probe_results, probe_results_path, probe_weights_path = _load_probe_results(probe_path, int(probe_layer))
    if probe_results.get("context_policy") != CONTEXT_POLICY:
        raise ValueError(f"{probe_results_path} has context_policy={probe_results.get('context_policy')!r}; "
                         f"expected {CONTEXT_POLICY!r}")
    hp = probe_results.get("hyperparams", {})
    aggregation = hp.get("sentence_aggregation", "last")
    max_sentences = hp.get("max_sentences")
    hp_window = _normalize_optional_positive_int(
        hp.get("max_probe_input_tokens", hp.get("max_seq_tokens")), "probe hyperparam max_probe_input_tokens")
    window = max_probe_input_tokens if max_probe_input_tokens is not None else hp_window

    trace_labels = load_solution_attribution_data(str(attr_path), attribution_glob=attribution_glob)
    by_question = {}
    for q_id, t_idx in sorted(trace_labels):
        by_question.setdefault(q_id, []).append(t_idx)
    n_questions = max(by_question) + 1
    split, split_path = _load_split(probe_path, attr_path, split_file)
    train_data_name = probe_results.get("data_name", data_name)
    same_dataset = train_data_name.split("/")[-1].casefold() == data_name.split("/")[-1].casefold()
    questions = [q for q in _select_question_ids(n_questions, split, eval_question_subset,
                                                 data_name if same_dataset else train_data_name, data_name)
                 if q in by_question]
    if max_questions is not None:
        questions = questions[:max_questions]
    if not questions:
        raise ValueError("No questions selected")
    resolved_subset = eval_question_subset
    if resolved_subset == "auto":
        resolved_subset = "eval" if split is not None and same_dataset else "all"

    lm = load_nnsight_model(model, device=device, device_map=lm_device_map)
    tokenizer = lm.tokenizer
    cfg = detect_model_config(lm)
    layer = int(probe_layer)
    if layer < 0:
        layer += cfg.n_layers
    if not (0 <= layer < cfg.n_layers):
        raise ValueError(f"probe_layer={probe_layer} -> invalid layer {layer}")

    probe = SentenceCausalProbe(cfg.d_model, hidden_dim=int(hp.get("hidden_dim", 64)),
                                dropout=float(hp.get("dropout", 0.1)), n_classes=3)
    probe.load_state_dict(torch.load(probe_weights_path, map_location="cpu", weights_only=True))
    probe.to(device).eval()

    out_path = Path(output_dir) if output_dir else \
        probe_path / f"early_exit_scoreonly_{data_name.split('/')[-1]}_L{layer}"
    out_path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "mode": "score_only",
        "model": model, "data_name": data_name, "probe_dir": str(probe_path),
        "probe_results": str(probe_results_path), "probe_weights": str(probe_weights_path),
        "attr_dir": str(attr_path), "token_source": "attribution full_ids", "probe_layer": layer, "task_mode": "three_way",
        "context_policy": CONTEXT_POLICY, "sentence_aggregation": aggregation,
        "max_probe_input_tokens": window, "exit_ks": k_values,
        "class2_prob_thresholds": p2_values, "class2_margin_thresholds": m_values,
        "eval_question_subset": resolved_subset, "probe_train_data_name": train_data_name,
        "question_split": str(split_path) if split_path else None, "n_eval_questions": len(questions),
    }
    print(f"{model} | {data_name} | L{layer} | window={window} | subset={resolved_subset} | "
          f"{len(questions)} questions / {sum(len(by_question[q]) for q in questions)} traces -> {out_path}")
    if same_dataset and resolved_subset != "eval":
        print("WARNING: evaluating on the probe's training dataset without the eval split "
              "(question_split.json not found?) -> in-distribution numbers include training questions.")

    all_records, t0 = [], time.time()
    for qi, q_id in enumerate(questions):
        q_file = out_path / f"early_exit_q{q_id:04d}.json"
        if q_file.exists() and not overwrite:
            with open(q_file) as f:
                all_records.extend(json.load(f)["traces"])
            continue
        idxs = by_question[q_id]
        if max_traces_per_question is not None:
            idxs = idxs[:max_traces_per_question]
        q_records = []
        for t_idx in idxs:
            key = (q_id, t_idx)
            label = trace_labels[key]
            full_ids = list(label["full_ids"])
            last_end = max(int(sp["end_pos"]) for sp in label["unit_spans"])
            if last_end > len(full_ids):
                print(f"  Q{q_id} T{t_idx}: skipped (spans exceed full_ids)")
                continue
            ids = full_ids[:last_end]          # causal model: nothing after the last sentence is needed
            try:
                resid = _collect_layer(lm, cfg, torch.tensor([ids], device=device), layer)
                scored = _score_sentences(probe, resid, layer, trace_labels[key], aggregation, device,
                                          max_sentences=max_sentences, max_probe_input_tokens=window)
                del resid
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                    print(f"  Q{q_id} T{t_idx}: skipped (OOM)")
                    continue
                raise
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            experiments = {}
            for name, k, p2, m in variants:
                idx = _first_class2_run(scored, k, class2_prob_threshold=p2, class2_margin_threshold=m)
                experiments[name] = {
                    "experiment": name, "k": k,
                    "class2_prob_threshold": p2, "class2_margin_threshold": m,
                    "fallback_full": idx is None,
                    "exit_sentence_idx": None if idx is None else int(scored[idx]["sentence_index"]),
                    "exit_sentence_frac": None if idx is None else (idx + 1) / max(len(scored), 1),
                }
            q_records.append({
                "trace_index": t_idx, "n_tokens_full": len(full_ids), "n_tokens_scored": len(ids),
                "scored_sentences": scored, "experiments": experiments,
            })
        _save_json(q_file, {"metadata": metadata, "question_id": q_id, "traces": q_records})
        all_records.extend(q_records)
        el = time.time() - t0
        print(f"  Q{q_id}: {len(q_records)} traces  [{qi + 1}/{len(questions)}, "
              f"~{el / (qi + 1) * (len(questions) - qi - 1) / 60:.1f}m left]")

    _save_json(out_path / "summary.json", {
        "metadata": {**metadata, "timestamp": datetime.now().isoformat()},
        "elapsed_seconds": time.time() - t0,
        "n_traces": len(all_records),
        "boundary_metrics": _boundary_metrics_from_results(all_records, variants),
    })
    print(f"Done: {len(all_records)} traces -> {out_path / 'summary.json'}")


if __name__ == "__main__":
    fire.Fire(main)
