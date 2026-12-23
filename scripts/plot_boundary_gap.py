#!/usr/bin/env python3
"""
Gap between the probe-predicted commitment boundary and the gold one.

Reads the per-question outputs of attributions/solution_probe_early_exit_exps.py
(early_exit_qXXXX.json) for one in-distribution run and any number of OOD runs,
aligns every trajectory on its gold boundary and plots:

  (A) boundary-aligned firing rate: P(probe predicts final_guess) at each
      sentence offset from the gold boundary, pooled over all trajectories
      (shaded = 95% cluster-bootstrap CI over questions). The dashed line is the
      same rate for the gold labels, i.e. what a perfect probe would draw.
  (B) per exit rule k: distribution of delta = exit_sentence - gold_sentence
      (negative = fires early, 0 = exact, positive = late), plus the share of
      trajectories where the probe never fires (fallback to full CoT).

Gold boundary (--gold):
  first   first sentence labelled final_guess (2). Same definition used by the
          boundary metrics in solution_probe_early_exit_exps.py (default).
  stable  first sentence after which every label stays final_guess.

Usage
  python plot_boundary_gap.py --probe_dir <probe_dir>        # auto: early_exit_* subdirs,
                                                             # ID = probe's training dataset
  python plot_boundary_gap.py --id runs/early_exit_MATH-500 \
         --ood runs/early_exit_AIME2025 runs/early_exit_GPQA-Diamond --split_ood
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical slots (light surface): ID first, OOD datasets after.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- loading
def run_data_name(run_dir: Path) -> str:
    for p in [run_dir / "summary.json", *sorted(run_dir.glob("early_exit_q*.json"))[:1]]:
        if p.exists():
            with open(p) as f:
                return str(json.load(f)["metadata"]["data_name"]).split("/")[-1]
    return run_dir.name


def gold_index(labels, mode):
    if mode == "first":
        return next((i for i, l in enumerate(labels) if l == 2), None)
    if not labels or labels[-1] != 2:
        return None
    i = len(labels) - 1
    while i > 0 and labels[i - 1] == 2:
        i -= 1
    return i


def load_run(run_dir: Path, group: str, dataset: str, gold_mode: str):
    """One record per trajectory."""
    recs = []
    for fp in sorted(run_dir.glob("early_exit_q*.json")):
        with open(fp) as f:
            q = json.load(f)
        for tr in q.get("traces", []):
            scored = tr.get("scored_sentences") or []
            if not scored:
                continue
            labels = [int(s["label"]) for s in scored]
            preds = [int(s["pred"]) for s in scored]
            p2 = [float(s["probs"][2]) if len(s.get("probs") or []) > 2 else np.nan for s in scored]
            pos = {int(s["sentence_index"]): i for i, s in enumerate(scored)}
            exits = {}
            for name, res in tr.get("experiments", {}).items():
                if not name.startswith("early_exit_k"):
                    continue
                idx = res.get("exit_sentence_idx")
                exits[name] = None if (idx is None or res.get("fallback_full")) else pos.get(int(idx))
            recs.append(dict(
                group=group, dataset=dataset, question_id=int(q["question_id"]),
                trace_index=int(tr["trace_index"]), n=len(scored),
                labels=labels, preds=preds, p2=p2,
                gold=gold_index(labels, gold_mode), exits=exits,
            ))
    if not recs:
        raise SystemExit(f"No early_exit_q*.json trajectories found in {run_dir}")
    return recs


def discover(probe_dir: Path):
    res = sorted(probe_dir.glob("solution_probe_results_L*.json"))
    train = None
    if res:
        with open(res[0]) as f:
            train = str(json.load(f).get("data_name", "")).split("/")[-1] or None
    runs = [d for d in sorted(probe_dir.iterdir()) if d.is_dir() and d.name.startswith("early_exit")]
    id_runs, ood_runs = [], []
    for d in runs:
        (id_runs if train and run_data_name(d) == train else ood_runs).append(d)
    if not id_runs:
        raise SystemExit(f"Could not identify the ID run under {probe_dir} (train data_name={train!r}); use --id/--ood.")
    return id_runs, ood_runs


def exit_variants(recs):
    names = sorted({n for r in recs for n in r["exits"]},
                   key=lambda n: (int(n.split("_k")[1].split("_")[0]), n))
    return names


# ---------------------------------------------------------------- stats
def aligned_matrix(recs, key, W):
    """rows = trajectories with a gold boundary, cols = offsets -W..W (NaN if outside trace)."""
    rows, qids = [], []
    for r in recs:
        g = r["gold"]
        if g is None:
            continue
        row = np.full(2 * W + 1, np.nan)
        for j, d in enumerate(range(-W, W + 1)):
            i = g + d
            if 0 <= i < r["n"]:
                v = r[key][i]
                row[j] = float(v == 2) if key in ("preds", "labels") else v
        rows.append(row)
        qids.append((r["dataset"], r["question_id"]))
    return np.array(rows), np.array([hash(q) for q in qids])


def cluster_boot(mat, clusters, n_boot=500, seed=0):
    mean = np.nanmean(mat, axis=0)
    uniq = np.unique(clusters)
    idx = [np.where(clusters == c)[0] for c in uniq]
    sums = np.array([np.nansum(mat[i], axis=0) for i in idx])
    cnts = np.array([np.sum(~np.isnan(mat[i]), axis=0) for i in idx])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.integers(0, len(uniq), len(uniq))
        with np.errstate(invalid="ignore", divide="ignore"):
            boots.append(sums[s].sum(0) / cnts[s].sum(0))
    lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
    return mean, lo, hi, np.sum(~np.isnan(mat), axis=0)


def gap_stats(recs, name):
    deltas, miss, n_pos, false_trig, n_neg = [], 0, 0, 0, 0
    for r in recs:
        e = r["exits"].get(name)
        if r["gold"] is None:
            n_neg += 1
            false_trig += int(e is not None)
            continue
        n_pos += 1
        if e is None:
            miss += 1
        else:
            deltas.append(e - r["gold"])
    d = np.array(deltas)
    return dict(
        deltas=d, n_pos=n_pos, miss=miss, n_neg=n_neg, false_trig=false_trig,
        early=float(np.mean(d < 0) * len(d) / n_pos) if n_pos else 0,
        exact=float(np.mean(d == 0) * len(d) / n_pos) if n_pos else 0,
        late=float(np.mean(d > 0) * len(d) / n_pos) if n_pos else 0,
        miss_rate=miss / n_pos if n_pos else 0,
        median=float(np.median(d)) if len(d) else np.nan,
    )


# ---------------------------------------------------------------- plotting
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=3)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot(groups, ks, W, out, gold_mode, title):
    """groups: list of (label, color, recs)."""
    n_k = len(ks)
    fig = plt.figure(figsize=(max(10, 3.2 * n_k), 8.6 + 0.22 * len(groups)), dpi=150)
    gs = fig.add_gridspec(3, n_k, height_ratios=[1.05, 1, 0.16 + 0.07 * len(groups)],
                          hspace=0.62, wspace=0.18)
    table_rows = {lab: [] for lab, _, _ in groups}
    offs = np.arange(-W, W + 1)

    # (A) aligned firing rate
    axA = fig.add_subplot(gs[0, :])
    style(axA)
    axA.axvline(0, color=TEXT2, lw=1, ls=(0, (2, 2)))
    axA.text(0.3, 1.02, "gold boundary", color=TEXT2, fontsize=8.5, va="bottom")
    for lab, col, recs in groups:
        P, cl = aligned_matrix(recs, "preds", W)
        L, _ = aligned_matrix(recs, "labels", W)
        m, lo, hi, cnt = cluster_boot(P, cl)
        ok = cnt >= 20
        axA.fill_between(offs[ok], lo[ok], hi[ok], color=col, alpha=0.15, lw=0)
        axA.plot(offs[ok], m[ok], color=col, lw=2, marker="o", ms=3.2,
                 mec="white", mew=0.8, label=f"{lab} · probe (n={len(P)})")
        lm = np.nanmean(L, axis=0)
        axA.plot(offs[ok], lm[ok], color=col, lw=1.2, ls=(0, (4, 2)), alpha=0.9,
                 label=f"{lab} · gold labels")
    axA.set_xlim(-W - 0.5, W + 0.5)
    axA.set_ylim(-0.02, 1.05)
    axA.set_xlabel("sentences relative to gold boundary", color=TEXT2, fontsize=9)
    axA.set_ylabel("P(pred = final_guess)", color=TEXT2, fontsize=9)
    axA.set_title("A · Probe firing rate aligned on the gold commitment boundary (all trajectories pooled)",
                  loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    axA.legend(frameon=False, fontsize=8, ncol=1, loc="lower right", bbox_to_anchor=(1, 0.04))

    # (B) exit gap per k
    G = len(groups)
    bw = 0.8 / G
    edges = np.arange(-W, W + 1)
    shared = None
    lines = []
    for j, name in enumerate(ks):
        ax = fig.add_subplot(gs[1, j], sharey=shared)
        shared = shared or ax
        style(ax)
        ax.axvline(0, color=TEXT2, lw=1, ls=(0, (2, 2)))
        lines = []
        for g, (lab, col, recs) in enumerate(groups):
            st = gap_stats(recs, name)
            d = np.clip(st["deltas"], -W, W)
            frac = np.array([(d == e).sum() for e in edges]) / max(st["n_pos"], 1)
            x = edges + (g - (G - 1) / 2) * bw
            ax.bar(x, frac, width=bw * 0.92, color=col, lw=0)
            ax.bar(W + 5 + (g - (G - 1) / 2) * bw, st["miss_rate"], width=bw * 0.92, color=col, lw=0,
                   hatch="////", edgecolor="white")
            table_rows[lab].append(f"{st['early']:.0%} / {st['exact']:.0%} / {st['late']:.0%} / "
                                   f"{st['miss_rate']:.0%}   med Δ {st['median']:+.0f}")
        ticks = [-W, 0, W, W + 5]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"≤{-W}", "0", f"≥+{W}", "miss"])
        ax.set_xlim(-W - 1, W + 6.2)
        k = name.split("_k")[1]
        ax.set_title(f"B · exit rule k={k}", loc="left", fontsize=10, color=TEXT, fontweight="bold")
        ax.set_xlabel("Δ = probe exit − gold (sentences)", color=TEXT2, fontsize=8.5)
        if j == 0:
            ax.set_ylabel("share of trajectories", color=TEXT2, fontsize=9)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    axT = fig.add_subplot(gs[2, :])
    axT.axis("off")
    col_labels = [f"k={n.split('_k')[1]}" for n in ks]
    tb = axT.table(cellText=[table_rows[lab] for lab, _, _ in groups],
                   rowLabels=[lab for lab, _, _ in groups], colLabels=col_labels,
                   loc="upper center", cellLoc="center", rowLoc="right", edges="horizontal")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(TEXT if r > 0 else TEXT2)
        cell.set_height(0.24)
    for g, (lab, col, _) in enumerate(groups):
        tb[g + 1, -1].get_text().set_color(TEXT)
        tb[g + 1, -1].set_text_props(fontweight="bold")
    axT.set_title("early / exact / late / miss  (share of trajectories with a gold boundary)  ·  median Δ over fired traces",
                  loc="left", fontsize=9, color=TEXT2)

    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.935, f"gold = {'first final_guess label' if gold_mode == 'first' else 'start of stable final_guess suffix'} · "
             "A: shaded = 95% bootstrap CI over questions; offsets with <20 trajectories hidden · "
             f"B: tails clipped at ±{W}",
             fontsize=8, color=TEXT2)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    if str(out).endswith(".png"):
        fig.savefig(Path(out).with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


# ---------------------------------------------------------------- ridgeline by CB position
def cb_pct(r):
    """Gold CB position as % of CoT kept through the CB sentence: same convention as the exit position."""
    return 100 * (r["gold"] + 1) / max(r["n"], 1)


def in_bin(x, lo, hi, last):
    return lo <= x < hi or (last and x == hi)


def plot_ridge(groups, k_name, cb_bins, fire_step, out, gold_mode, title, min_n=10, height=0.88):
    """Rows = trajectories binned by gold-CB position (% of CoT); columns = groups.
    Each row: frequency of where the probe exit fires (% of CoT), CB band shaded, 'miss' bar at the right."""
    nb = len(cb_bins) - 1
    G = len(groups)
    if any(abs(e / fire_step - round(e / fire_step)) > 1e-9 for e in cb_bins):
        raise SystemExit("--cb_bins edges must be multiples of --fire_step so rows and bars share bin edges")
    k = k_name.split("_k")[1]
    fedges = np.arange(0, 100 + fire_step, fire_step)
    centers = (fedges[:-1] + fedges[1:]) / 2
    miss_x = 100 + 2.2 * fire_step

    # pass 1: frequencies, so every ridge shares one scale
    H = {}
    for g, (lab, col, recs) in enumerate(groups):
        for b in range(nb):
            lo, hi = cb_bins[b], cb_bins[b + 1]
            sub = [r for r in recs if r["gold"] is not None and in_bin(cb_pct(r), lo, hi, b == nb - 1)]
            fire = [100 * (r["exits"][k_name] + 1) / r["n"] for r in sub if r["exits"].get(k_name) is not None]
            miss = sum(r["exits"].get(k_name) is None for r in sub)
            hist = np.histogram(fire, bins=fedges)[0] / max(len(sub), 1)
            gpos = [cb_pct(r) for r in sub]
            ghist = np.histogram(gpos, bins=fedges)[0] / max(len(sub), 1)
            early = sum(r["exits"].get(k_name) is not None and r["exits"][k_name] < r["gold"]
                        for r in sub) / max(len(sub), 1)                 # exit before this trace's gold CB
            H[g, b] = dict(n=len(sub), hist=hist, ghist=ghist, miss=miss / max(len(sub), 1), early=early,
                           med=float(np.median(fire)) if fire else np.nan)
    vmax = max([max(h["hist"].max(), h["ghist"].max(), h["miss"]) for h in H.values() if h["n"] >= min_n] + [1e-9])

    fig, axes = plt.subplots(1, G, figsize=(5.2 * G + 1.6, 1.1 + 0.55 * nb), dpi=150,
                             sharey=True, gridspec_kw=dict(wspace=0.06))
    axes = np.atleast_1d(axes)
    for g, (lab, col, recs) in enumerate(groups):
        ax = axes[g]
        for b in range(nb):
            base = nb - 1 - b                       # early CB on top
            h = H[g, b]
            ax.plot([0, miss_x + fire_step], [base, base], color="#cfcfcf", lw=0.8, zorder=2)
            if h["n"] < min_n:
                ax.text(50, base + 0.25, f"n={h['n']} < {min_n}", ha="center", fontsize=7.5, color=TEXT2)
                continue
            ax.bar(centers, h["hist"] / vmax * height, width=fire_step * 0.86, bottom=base,
                   color=col, lw=0, zorder=3)
            nz = np.nonzero(h["ghist"])[0]
            i0, i1 = (nz[0], nz[-1] + 1) if len(nz) else (0, 0)
            gy = base + np.repeat(h["ghist"][i0:i1], 2) / vmax * height
            gx = np.repeat(fedges[i0:i1 + 1], 2)[1:-1]
            if len(gx):
                ax.plot(np.r_[gx[0], gx, gx[-1]], np.r_[base, gy, base], color=TEXT, lw=1.1,
                        ls=(0, (3, 2)), zorder=4)
            ax.bar([miss_x], [h["miss"] / vmax * height], width=fire_step * 0.86, bottom=base,
                   color=col, lw=0, zorder=3, hatch="////", edgecolor="white")
            ax.text(miss_x + 1.2 * fire_step, base + 0.08,
                    f"n={h['n']}\nmed {h['med']:.0f}%\npre-CB {h['early']:.0%}",
                    fontsize=6.6, color=TEXT2, va="bottom", linespacing=1.15)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors=TEXT2, labelsize=8.5, length=3)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-1, miss_x + 5.5 * fire_step)
        ax.set_xticks([0, 25, 50, 75, 100, miss_x])
        ax.set_xticklabels(["0", "25", "50", "75", "100", "miss"])
        ax.set_xlabel(f"probe exit position (% of CoT sentences), k={k}", color=TEXT2, fontsize=9)
        ax.set_title(lab, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    axes[0].set_yticks([nb - 1 - b + 0.3 for b in range(nb)])
    axes[0].set_yticklabels([f"CB at {cb_bins[b]:g}–{cb_bins[b + 1]:g}%" for b in range(nb)],
                            fontsize=8.5, color=TEXT2)
    axes[0].set_ylim(-0.1, nb - 1 + height + 0.1)
    fig.suptitle(title, x=0.01, y=1.01, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    fig.text(0.01, -0.01,
             f"Rows: trajectories grouped by where the gold CB falls ((gold sentence + 1) / #sentences, same convention as the exit; "
             f"gold = {'first final_guess label' if gold_mode == 'first' else 'start of stable final_guess suffix'}). "
             f"Dashed outline = where the true CB falls. Bars = share of the row's trajectories whose probe exit lands in each "
             f"{fire_step:g}% slice; hatched = never fires.\n"
             f"Common scale across rows and columns: tallest bar = {vmax:.0%} of its row.  "
             f"pre-CB = exit strictly before that trajectory's gold CB sentence.",
             fontsize=7.8, color=TEXT2, va="top")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=TEXT2, label="probe exit"),
                        Line2D([], [], color=TEXT, lw=1.1, ls=(0, (3, 2)), label="true CB (gold)"),
                        Patch(facecolor=TEXT2, hatch="////", edgecolor="white", label="never fires")],
               frameon=False, fontsize=8.5, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 1.02))
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    if str(out).endswith(".png"):
        fig.savefig(Path(out).with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


def write_csv(groups, ks, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "dataset", "question_id", "trace_index", "n_sentences", "gold_idx", "gold_frac",
                    *[f"exit_{k}" for k in ks], *[f"delta_{k}" for k in ks]])
        for lab, _, recs in groups:
            for r in recs:
                ex = [r["exits"].get(k) for k in ks]
                dl = [None if (e is None or r["gold"] is None) else e - r["gold"] for e in ex]
                w.writerow([lab, r["dataset"], r["question_id"], r["trace_index"], r["n"], r["gold"],
                        None if r["gold"] is None else round(cb_pct(r) / 100, 4), *ex, *dl])
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe_dir", type=Path)
    ap.add_argument("--id", nargs="*", type=Path, default=[])
    ap.add_argument("--ood", nargs="*", type=Path, default=[])
    ap.add_argument("--split_ood", action="store_true", help="one series per OOD dataset (max 3)")
    ap.add_argument("--gold", choices=["first", "stable"], default="first")
    ap.add_argument("--ks", default=None, help="exit variants to show, e.g. 1,2,5,10 (default: all plain k)")
    ap.add_argument("--window", type=int, default=15, help="offset range ±W in sentences")
    ap.add_argument("--out", type=Path, default=Path("boundary_gap.png"))
    ap.add_argument("--ridge", action="store_true", help="also draw the ridgeline split by gold-CB position")
    ap.add_argument("--cb_bins", default="0,10,20,30,40,50,60,70,80,90,100",
                    help="bin edges (%% of CoT) for the ridgeline")
    ap.add_argument("--ridge_k", type=int, default=2, help="exit rule k for the ridgeline")
    ap.add_argument("--fire_step", type=float, default=5, help="bar width (%% of CoT) in the ridgeline")
    ap.add_argument("--min_n", type=int, default=10)
    ap.add_argument("--title", default="Probe vs gold commitment boundary — in- vs out-of-distribution")
    a = ap.parse_args()

    id_runs, ood_runs = (discover(a.probe_dir) if a.probe_dir else ([], []))
    id_runs += a.id
    ood_runs += a.ood
    if not id_runs and not ood_runs:
        ap.error("give --probe_dir or --id/--ood")

    id_recs = [r for d in id_runs for r in load_run(d, "ID", run_data_name(d), a.gold)]
    ood_by_ds = defaultdict(list)
    for d in ood_runs:
        ds = run_data_name(d)
        ood_by_ds[ds] += load_run(d, "OOD", ds, a.gold)

    groups = []
    if id_recs:
        ds = "+".join(sorted({r["dataset"] for r in id_recs}))
        groups.append((f"ID ({ds})", SERIES[0], id_recs))
    if ood_by_ds:
        if a.split_ood:
            if len(ood_by_ds) > 3:
                raise SystemExit("--split_ood supports at most 3 OOD datasets (colour cap); drop it to pool.")
            for i, (ds, recs) in enumerate(sorted(ood_by_ds.items())):
                groups.append((f"OOD ({ds})", SERIES[1 + i], recs))
        else:
            pooled = [r for recs in ood_by_ds.values() for r in recs]
            groups.append((f"OOD ({'+'.join(sorted(ood_by_ds))})", SERIES[1], pooled))

    all_recs = [r for _, _, recs in groups for r in recs]
    ks = exit_variants(all_recs)
    plain = [n for n in ks if "_p2" not in n and "_m" not in n]
    if a.ks:
        want = {f"early_exit_k{int(k)}" for k in a.ks.split(",")}
        ks = [n for n in ks if n in want]
    else:
        ks = plain or ks

    for lab, _, recs in groups:
        n_gold = sum(r["gold"] is not None for r in recs)
        print(f"{lab}: {len(recs)} trajectories, {n_gold} with a gold boundary")
        for name in ks:
            st = gap_stats(recs, name)
            print(f"  {name:<18} early={st['early']:.3f} exact={st['exact']:.3f} late={st['late']:.3f} "
                  f"miss={st['miss_rate']:.3f} median_delta={st['median']:+.1f} "
                  f"false_trigger_no_gold={st['false_trig']}/{st['n_neg']}")

    plot(groups, ks, a.window, a.out, a.gold, a.title)
    write_csv(groups, ks, a.out.with_suffix(".csv"))
    if a.ridge:
        bins = [float(x) for x in a.cb_bins.split(",")]
        plot_ridge(groups, f"early_exit_k{a.ridge_k}", bins, a.fire_step,
                   a.out.with_name(a.out.stem + "_by_cb_position" + a.out.suffix),
                   a.gold, a.title, min_n=a.min_n)


if __name__ == "__main__":
    main()
