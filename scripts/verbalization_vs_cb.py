#!/usr/bin/env python3
"""
Verbalization vs commitment boundary — CPU only, reads sentence-causal attribution files.

For every trace it finds:
  t_cb          first sentence labelled final_guess (2)                     [same gold as the probe eval]
  t_cb_stable   start of the final all-2 suffix of labels
  t_verb        first sentence whose text STATES the final answer in a concluding form
                (\\boxed{X}, "answer is X", "final answer: X", "so/thus/therefore ... = X", ...)
  t_mentioned   first sentence containing ANY expression equivalent to the final answer
                (also "= X" mid-derivation, $X$, bare X) -> upper bound on verbalization, noisy
  t_verb_stable first concluding statement of the final answer after which no concluding
                statement of a DIFFERENT answer appears (the model stops revising)

Equivalence with the full-CoT answer (semantic_guess_labels.full_cot_extracted_answer) uses the
same rules as vllm_sentence_causal.py: normalized exact match, then math-verify (math domain);
option letter (mcq); normalized exact (string).

Outputs (in --out_dir):
  verbalization_traces.csv   one row per trace (join with probe scores on dataset,question_id,trace_index)
  verbalization_hits.jsonl   every matched sentence with the matched candidate (for manual audit)
  verb_vs_cb_<model>.png/.pdf ridgeline: rows = gold-CB position, bars = where t_verb falls,
                             dashed = true CB; one column per dataset
  summary printed + verbalization_summary.csv

Usage
  python -s scripts/verbalization_vs_cb.py --root /share/.../neurohike_outputs_new --out_dir verb_out
  python -s scripts/verbalization_vs_cb.py --attr_dirs <dir1> <dir2> --out_dir verb_out
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- normalization (mirrors vllm_sentence_causal.py)


def norm_text(a):
    if a is None:
        return ""
    t = str(a).strip().strip("$").strip()
    t = re.sub(r"^\\text\{(.+)\}$", r"\1", t).strip()
    if re.fullmatch(r"\(?[A-Za-z]\)?\.?", t):
        t = t.strip("().").upper()
    return re.sub(r"\s+", "", t).casefold()


def norm_mcq(a):
    if a is None:
        return ""
    t = str(a).strip().strip("$").strip()
    t = re.sub(r"^\\text\{(.+)\}$", r"\1", t).strip()
    m = re.match(r"^\(?\s*([A-Za-z])\s*\)?\s*(?:[.:)\]]|\s|$)", t)
    return m.group(1).casefold() if m else norm_text(t)


def _variants(x):
    x = str(x).strip()
    n = x.replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac").replace(r"\left", "").replace(r"\right", "")
    out = []
    for v in (x, f"${x}$", n, f"${n}$"):
        if v and v not in out:
            out.append(v)
    return out


try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAVE_MV = True
except Exception:  # noqa: BLE001
    HAVE_MV = False


@lru_cache(maxsize=200_000)
def _parsed(x):
    """Parse $-delimited variants first. Raw text only if none parses: on raw text math-verify
    extracts the first number it sees (2\\sqrt{3} -> 2), which would create false matches."""
    def go(vs):
        res = []
        for v in vs:
            try:
                p = _mv_parse(v)
            except Exception:  # noqa: BLE001
                continue
            if p:
                res.append(p)
        return res
    vs = _variants(x)
    return tuple(go([v for v in vs if v.startswith("$")]) or go([v for v in vs if not v.startswith("$")]))


@lru_cache(maxsize=500_000)
def equivalent(ref, cand, domain):
    if domain == "mcq":
        r, c = norm_mcq(ref), norm_mcq(cand)
        return bool(r) and bool(c) and r == c
    r, c = norm_text(ref), norm_text(cand)
    if not r or not c:
        return False
    if r == c:
        return True
    if domain == "string" or not HAVE_MV:
        return False
    # cheap filters before math-verify: must share a digit/latex flavour and be of comparable size
    if len(c) > 3 * len(r) + 12:
        return False
    if bool(re.search(r"\d", r)) and not re.search(r"\d", c):
        return False
    for pr in _parsed(ref):
        for pc in _parsed(cand):
            try:
                if _mv_verify(pr, pc):
                    return True
            except Exception:  # noqa: BLE001
                continue
    return False


# ----------------------------------------------------------------- candidate extraction


def boxed_contents(s):
    out, i = [], 0
    while True:
        j = s.find("\\boxed{", i)
        if j < 0:
            return out
        k, depth = j + 7, 1
        while k < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[k], 0)
            k += 1
        if depth == 0:
            out.append(s[j + 7:k - 1])
        i = k


CONCLUDE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|result|solution)\s*(?:is|=|:|should\s+be|would\s+be|must\s+be)\s*[:\s]*"
    r"(?:\*\*)?\s*(\$[^$]{1,80}\$|\\\([^)]{1,80}\\\)|[^\n]{1,60}?)\s*(?:\*\*)?(?=[,;](?:\\s|$)|\\.(?:\\s|$)|\\n|$)",
    re.I)
SO_EQ = re.compile(r"(?:^|\b)(?:so|thus|therefore|hence|which\s+gives|we\s+get|that\s+gives)\b[^.\n]{0,80}?=\s*"
                   r"(\$[^$]{1,60}\$|[^=\n;]{1,40}?)\s*(?=[,;](?:\\s|$)|\\.(?:\\s|$)|\\n|$)", re.I)
MCQ_CONCLUDE = re.compile(
    r"(?i:answer|correct\s+(?:answer|option|choice)|option|choice)\s*(?i:is|=|:|would\s+be|should\s+be|must\s+be)\s*"
    r"(?:\*\*)?\s*(?i:option\s+|choice\s+)?\(?([A-J])\)?(?![A-Za-z])")
MCQ_MENTION = re.compile(r"\((?P<a>[A-J])\)|\b(?i:option|choice)\s+\(?(?P<b>[A-J])\)?(?![A-Za-z])")
SO_IS = re.compile(r"(?:^|\b)(?:so|thus|therefore|hence)\b[^.\n]{0,60}?\b(?:is|equals)\s+"
                   r"(\$[^$]{1,60}\$|[^\n;]{1,40}?)\s*(?=[,;](?:\s|$)|\.(?:\s|$)|\n|$)", re.I)
THE_IS = re.compile(r"^\s*(?:(?:so|thus|therefore|hence|finally)\s*,?\s*)?the\s+(?:[\w\-']+\s+){0,5}?"
                    r"(?:is|equals|=)\s+(.{1,80}?)\s*[.!]?\s*$", re.I | re.S)
FINAL_HDR = re.compile(r"final\s+answer\s*(?:\*\*)?\s*[:=]?\s*(?:\*\*)?\s*(\$[^$]{1,80}\$|[^\n]{1,60}?)\s*"
                       r"(?=[,;](?:\s|$)|\.(?:\s|$)|\n|$)", re.I)
MATH_INLINE = re.compile(r"\$([^$]{1,80})\$|\\\((.{1,80}?)\\\)")
RHS = re.compile(r"=\s*([^=\n;]{1,40}?)\s*(?=[,;](?:\s|$)|\.(?:\s|$)|\n|=|$)")
NUMLIKE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:/\d+)?(?![\w.])|\\[dt]?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}")


def clean(c):
    c = re.sub(r"^\*\*|\*\*$", "", c.strip()).strip()
    b = boxed_contents(c)
    if b:
        c = b[0]
    while c and c[-1] in " \t\n.,;:!?\"'":
        c = c[:-1]
    while c and c[0] in " \t\n:\"'":
        c = c[1:]
    if c.count("$") % 2:
        c = c.replace("$", "")
    for o, cl in ("()", "[]", "{}"):
        while c.endswith(cl) and c.count(cl) > c.count(o):
            c = c[:-1].rstrip()
        while c.startswith(o) and c.count(o) > c.count(cl):
            c = c[1:].lstrip()
    return c.strip()


def last_rhs(c):
    """'$21+49=70$' -> '70': a stated conclusion that is an equation states its last member."""
    inner = c.strip().strip("$").strip()
    return inner.split("=")[-1].strip() if "=" in inner else c


def candidates(text, domain, letter_mcq=True):
    """-> list of (candidate, tier).
    tier "final"  : explicit answer statement (\\boxed, "answer is", "final answer: X")  -> t_verb, and the only
                    tier that counts as committing to a DIFFERENT answer for t_verb_stable
    tier "strong" : concluding sentence ("so ... = X", "the sum is X.")                    -> t_verb
    tier "weak"   : any occurrence (mid-derivation "= X", $X$, bare number / word)         -> t_mentioned only"""
    out = [(b, "final") for b in boxed_contents(text)]
    if domain == "mcq" and letter_mcq:
        out += [(m.group(1), "final") for m in MCQ_CONCLUDE.finditer(text)]
        out += [(m.group("a") or m.group("b"), "weak") for m in MCQ_MENTION.finditer(text)]
        return [(clean(c), t) for c, t in out if clean(c)]
    out += [(m.group(1), "final") for m in CONCLUDE.finditer(text)]
    out += [(m.group(1), "final") for m in FINAL_HDR.finditer(text)]
    out += [(m.group(1), "strong") for m in SO_EQ.finditer(text)]
    out += [(m.group(1), "strong") for m in SO_IS.finditer(text)]
    out += [(m.group(1), "strong") for m in THE_IS.finditer(text)]
    out = [(last_rhs(c), t) if t != "weak" else (c, t) for c, t in out]
    if domain == "math":
        out += [(m.group(1) or m.group(2), "weak") for m in MATH_INLINE.finditer(text)]
        out += [(m.group(1), "weak") for m in RHS.finditer(text)]
        out += [(m.group(0), "weak") for m in NUMLIKE.finditer(text)]
    seen, res = set(), []
    for c, t in out:
        c = clean(c)
        if c and (c, t) not in seen:
            seen.add((c, t))
            res.append((c, t))
    return res


# ----------------------------------------------------------------- per trace


def span_label(sp):
    if sp.get("semantic_label") is not None:
        return int(sp["semantic_label"])
    g = sp.get("semantic_guess") or {}
    return int(g["semantic_label"]) if g.get("semantic_label") is not None else None


def first_two(labels):
    return next((i for i, l in enumerate(labels) if l == 2), None)


def stable_two(labels):
    if not labels or labels[-1] != 2:
        return None
    i = len(labels) - 1
    while i > 0 and labels[i - 1] == 2:
        i -= 1
    return i


def analyse_trace(tr, domain_default):
    meta = tr.get("semantic_guess_labels") or {}
    if tr.get("skipped") or not meta.get("enabled"):
        return None, []
    ref = meta.get("full_cot_extracted_answer")
    domain = meta.get("answer_domain") or domain_default
    spans = tr.get("sentence_spans") or []
    labels = [span_label(s) for s in spans]
    if not spans or ref is None or any(l is None for l in labels):
        return None, []
    n = len(spans)
    letter_mcq = domain != "mcq" or bool(re.fullmatch(r"\(?[A-Ja-j]\)?\.?", str(ref).strip()))
    eq_domain = domain if letter_mcq else "string"
    word_re = re.compile(r"(?<![\w])" + re.escape(str(ref).strip()) + r"(?![\w])", re.I)
    t_verb = t_any = None
    final_strong, other_strong = [], []
    hits = []
    for i, sp in enumerate(spans):
        txt = sp.get("text", "")
        strong_eq = weak_eq = strong_other = False
        for c, tier in candidates(txt, domain, letter_mcq):
            if equivalent(str(ref), c, eq_domain):
                hits.append({"sentence_index": i, "tier": tier, "candidate": c, "text": txt[:300]})
                if tier in ("final", "strong"):
                    strong_eq = True
                weak_eq = True
            elif tier == "final":
                strong_other = True
        if eq_domain == "string" and not weak_eq and word_re.search(txt):
            hits.append({"sentence_index": i, "tier": "weak", "candidate": str(ref), "text": txt[:300]})
            weak_eq = True
        if strong_eq:
            final_strong.append(i)
            t_verb = i if t_verb is None else t_verb
        if weak_eq and t_any is None:
            t_any = i
        if strong_other and not strong_eq:
            other_strong.append(i)
    last_other = max(other_strong) if other_strong else -1
    t_stable = next((i for i in final_strong if i > last_other), None)
    short = len(norm_text(ref)) <= 2 and domain == "math"
    row = dict(trace_index=int(tr["trace_index"]), n_sentences=n,
               domain=domain if letter_mcq else f"{domain}-word", answer=str(ref),
               short_answer=short, t_cb=first_two(labels), t_cb_stable=stable_two(labels),
               t_verb=t_verb, t_mentioned=t_any, t_verb_stable=t_stable,
               n_strong_final=len(final_strong), n_strong_other=len(other_strong))
    return row, hits


def analyse_file(args):
    path, model, dataset = args
    with open(path) as f:
        d = json.load(f)
    q = int(d["question_id"])
    rows, hits = [], []
    for tr in d.get("traces", []):
        row, h = analyse_trace(tr, "math")
        if row is None:
            continue
        row.update(model=model, dataset=dataset, question_id=q)
        rows.append(row)
        for x in h:
            x.update(model=model, dataset=dataset, question_id=q, trace_index=row["trace_index"])
        hits += h
    return rows, hits


def discover(root):
    out = []
    for d in sorted(Path(root).glob("*/*/contribution_graphs/sentence_causal/boxed")):
        if any(d.glob("question_*.json")):
            out.append((d, d.parts[-5], d.parts[-4]))
    return out


# ----------------------------------------------------------------- plotting

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2 = "#191919", "#666666"


def ridge(rows, model, datasets, out, verb_key, cb_bins, step, min_n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    nb, G = len(cb_bins) - 1, len(datasets)
    edges = np.arange(0, 100 + step, step)
    cen = (edges[:-1] + edges[1:]) / 2
    nv_x = 100 + 2.2 * step
    pct = lambda i, n: 100 * (i + 1) / n  # noqa: E731
    H = {}
    for g, ds in enumerate(datasets):
        rs = [r for r in rows if r["dataset"] == ds and r["t_cb"] is not None]
        for b in range(nb):
            lo, hi = cb_bins[b], cb_bins[b + 1]
            sub = [r for r in rs if lo <= pct(r["t_cb"], r["n_sentences"]) < hi
                   or (b == nb - 1 and pct(r["t_cb"], r["n_sentences"]) == hi)]
            n = len(sub)
            v = [pct(r[verb_key], r["n_sentences"]) for r in sub if r[verb_key] is not None]
            H[g, b] = dict(
                n=n,
                hist=np.histogram(v, edges)[0] / max(n, 1),
                ghist=np.histogram([pct(r["t_cb"], r["n_sentences"]) for r in sub], edges)[0] / max(n, 1),
                never=sum(r[verb_key] is None for r in sub) / max(n, 1),
                before=sum(r[verb_key] is not None and r[verb_key] < r["t_cb"] for r in sub) / max(n, 1),
                med_gap=float(np.median([r[verb_key] - r["t_cb"] for r in sub if r[verb_key] is not None]))
                if v else np.nan,
            )
    vmax = max([max(h["hist"].max(), h["ghist"].max(), h["never"]) for h in H.values() if h["n"] >= min_n] + [1e-9])
    fig, axes = plt.subplots(1, G, figsize=(5.2 * G + 1.6, 1.1 + 0.55 * nb), dpi=150, sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    axes = np.atleast_1d(axes)
    for g, ds in enumerate(datasets):
        ax, col = axes[g], SERIES[g % len(SERIES)]
        for b in range(nb):
            base, h = nb - 1 - b, H[g, b]
            ax.plot([0, nv_x + step], [base, base], color="#cfcfcf", lw=0.8, zorder=2)
            if h["n"] < min_n:
                ax.text(50, base + 0.25, f"n={h['n']} < {min_n}", ha="center", fontsize=7.5, color=TEXT2)
                continue
            ax.bar(cen, h["hist"] / vmax * 0.88, width=step * 0.86, bottom=base, color=col, lw=0, zorder=3)
            nz = np.nonzero(h["ghist"])[0]
            if len(nz):
                i0, i1 = nz[0], nz[-1] + 1
                gx = np.repeat(edges[i0:i1 + 1], 2)[1:-1]
                gy = base + np.repeat(h["ghist"][i0:i1], 2) / vmax * 0.88
                ax.plot(np.r_[gx[0], gx, gx[-1]], np.r_[base, gy, base], color=TEXT, lw=1.1, ls=(0, (3, 2)), zorder=4)
            ax.bar([nv_x], [h["never"] / vmax * 0.88], width=step * 0.86, bottom=base, color=col, lw=0,
                   zorder=3, hatch="////", edgecolor="white")
            ax.text(nv_x + 1.2 * step, base + 0.08,
                    f"n={h['n']}\nmed Δ {h['med_gap']:+.0f} sent\npre-CB {h['before']:.0%}",
                    fontsize=6.6, color=TEXT2, va="bottom", linespacing=1.15)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors=TEXT2, labelsize=8.5, length=3)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-1, nv_x + 5.5 * step)
        ax.set_xticks([0, 25, 50, 75, 100, nv_x])
        ax.set_xticklabels(["0", "25", "50", "75", "100", "never"])
        ax.set_xlabel("first verbalization of the final answer (% of CoT sentences)", color=TEXT2, fontsize=9)
        ax.set_title(ds, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    axes[0].set_yticks([nb - 1 - b + 0.3 for b in range(nb)])
    axes[0].set_yticklabels([f"CB at {cb_bins[b]:g}–{cb_bins[b + 1]:g}%" for b in range(nb)], fontsize=8.5, color=TEXT2)
    axes[0].set_ylim(-0.1, nb - 1 + 0.98)
    fig.suptitle(f"{model} — verbalization vs commitment boundary ({verb_key})", x=0.01, y=1.01, ha="left",
                 fontsize=12, color=TEXT, fontweight="bold")
    fig.legend(handles=[Patch(color=TEXT2, label="answer first stated"),
                        Line2D([], [], color=TEXT, lw=1.1, ls=(0, (3, 2)), label="true CB (gold)"),
                        Patch(facecolor=TEXT2, hatch="////", edgecolor="white", label="never stated")],
               frameon=False, fontsize=8.5, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 1.02))
    fig.text(0.01, -0.01,
             "Rows: traces grouped by gold CB position ((CB sentence + 1) / #sentences; gold = first final_guess label). "
             f"Bars = share of the row's traces whose answer is first stated in each {step:g}% slice.\n"
             "Δ = t_verb − t_CB in sentences (median over traces that state it). "
             "pre-CB = answer stated strictly before the causal commitment boundary.",
             fontsize=7.8, color=TEXT2, va="top")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(out).with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ----------------------------------------------------------------- main


def summarize(rows):
    keys = ("t_verb", "t_mentioned", "t_verb_stable")
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["dataset"]].append(r)
    for (m, ds), rs in sorted(groups.items()):
        pos = [r for r in rs if r["t_cb"] is not None]
        line = dict(model=m, dataset=ds, n_traces=len(rs), n_with_cb=len(pos),
                    short_answer_share=round(np.mean([r["short_answer"] for r in rs]), 3))
        for k in keys:
            v = [r for r in pos if r[k] is not None]
            d = [r[k] - r["t_cb"] for r in v]
            line.update({
                f"{k}_stated": round(len(v) / max(len(pos), 1), 3),
                f"{k}_before_cb": round(sum(x < 0 for x in d) / max(len(pos), 1), 3),
                f"{k}_at_cb": round(sum(x == 0 for x in d) / max(len(pos), 1), 3),
                f"{k}_after_cb": round(sum(x > 0 for x in d) / max(len(pos), 1), 3),
                f"{k}_median_gap": float(np.median(d)) if d else None,
            })
        out.append(line)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="neurohike_outputs root: scans <model>/<dataset>/contribution_graphs/sentence_causal/boxed")
    ap.add_argument("--attr_dirs", nargs="*", default=[], help="explicit attribution dirs (model/dataset taken from path)")
    ap.add_argument("--models", default=None, help="comma list to restrict --root scan")
    ap.add_argument("--out_dir", type=Path, default=Path("verb_out"))
    ap.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) - 1))
    ap.add_argument("--max_files", type=int, default=None, help="per dataset, for a quick test")
    ap.add_argument("--cb_bins", default="0,20,40,60,80,100")
    ap.add_argument("--step", type=float, default=5)
    ap.add_argument("--min_n", type=int, default=10)
    a = ap.parse_args()

    dirs = discover(a.root) if a.root else []
    for d in a.attr_dirs:
        d = Path(d)
        dirs.append((d, d.parts[-5], d.parts[-4]))
    if a.models:
        keep = set(a.models.split(","))
        dirs = [x for x in dirs if x[1] in keep]
    if not dirs:
        ap.error("no attribution dirs found")
    if not HAVE_MV:
        print("WARNING: math_verify not importable -> math equivalence falls back to normalized exact match")

    jobs = []
    for d, model, ds in dirs:
        files = sorted(f for f in d.glob("question_*.json")
                       if not f.name.endswith(("_eval.json", "_split.json")))
        if a.max_files:
            files = files[:a.max_files]
        print(f"{model:<32} {ds:<16} {len(files):>4} files  {d}")
        jobs += [(str(f), model, ds) for f in files]

    rows, hits = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (r, h) in enumerate(ex.map(analyse_file, jobs, chunksize=4)):
            rows += r
            hits += h
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} files")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["model", "dataset", "question_id", "trace_index", "n_sentences", "domain", "answer", "short_answer",
            "t_cb", "t_cb_stable", "t_verb", "t_mentioned", "t_verb_stable", "n_strong_final", "n_strong_other"]
    with open(a.out_dir / "verbalization_traces.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(a.out_dir / "verbalization_hits.jsonl", "w") as f:
        for h in hits:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    summ = summarize(rows)
    if summ:
        with open(a.out_dir / "verbalization_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0]))
            w.writeheader()
            w.writerows(summ)
    for s in summ:
        print(f"\n{s['model']} / {s['dataset']}: {s['n_traces']} traces, {s['n_with_cb']} with CB, "
              f"short answers {s['short_answer_share']:.0%}")
        for k in ("t_verb", "t_verb_stable", "t_mentioned"):
            print(f"  {k:<14} stated {s[f'{k}_stated']:.0%} | before CB {s[f'{k}_before_cb']:.0%} | "
                  f"at CB {s[f'{k}_at_cb']:.0%} | after CB {s[f'{k}_after_cb']:.0%} | median Δ {s[f'{k}_median_gap']}")

    bins = [float(x) for x in a.cb_bins.split(",")]
    for model in sorted({r["model"] for r in rows}):
        mrows = [r for r in rows if r["model"] == model]
        dss = sorted({r["dataset"] for r in mrows})
        for chunk in [dss[i:i + 4] for i in range(0, len(dss), 4)]:
            tag = "" if len(dss) <= 4 else "_" + "-".join(chunk)
            ridge(mrows, model, chunk, a.out_dir / f"verb_vs_cb_{model}{tag}.png", "t_verb", bins, a.step, a.min_n)
    print(f"\nCSV/JSONL/plots in {a.out_dir}")


if __name__ == "__main__":
    main()
