"""Regenerate the paper's main results tables from the experiment logs (reproducibility package, rubric E5).

    python eval/reproduce.py            # tables from results/*.csv  (no API calls)
    python eval/reproduce.py --rerun    # first re-runs every experiment; Gemini answers come from
                                        # results/cache/*.jsonl, so this also makes no new API calls
Writes results/main_table.md (all tables, Markdown) and paper/tables/*.tex (LaTeX, \\input by paper/main.tex).

Main table: for each reply condition, every metric is averaged over test cases within each generation seed, and
the table reports mean +- standard deviation over seeds. Differences against C0 use a paired bootstrap over cases
(seeds averaged per case) and a two-sided Wilcoxon signed-rank test.
"""
import argparse
import statistics as stt
import subprocess
import sys
from pathlib import Path

from common import RESULTS, ROOT, read_csv
from metrics import paired_bootstrap

TEX = ROOT / "paper" / "tables"
NAMES = {"none": "C0 conversation only", "random": "C1 random examples", "rag": "C2 RAG",
         "profile": "C3 style profile", "rag_profile": "C4 RAG + profile"}
METRICS = [("style_distance", "Style dist. $\\downarrow$"), ("sim_to_real", "Sim. to real $\\uparrow$"),
           ("diversity", "Diversity $\\uparrow$")]


def wilcoxon_p(d):
    try:
        from scipy.stats import wilcoxon
        d = [x for x in d if x != 0]
        return wilcoxon(d).pvalue if len(d) >= 5 else None
    except Exception:
        return None


def f(x, n=3):
    if x in (None, ""):
        return "--"
    v = float(x)
    if v == int(v) and abs(v) >= 1:
        return str(int(v))
    if v != 0 and abs(v) < 0.01:
        return f"{v:.2g}"
    return f"{v:.{n}f}"


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def tex_table(name, caption, header, rows, align=None):
    TEX.mkdir(parents=True, exist_ok=True)
    align = align or "l" + "c" * (len(header) - 1)
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    (TEX / f"{name}.tex").write_text(
        f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\\label{{tab:{name}}}\n\\footnotesize\n"
        f"\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{tabular}}{{{align}}}\n\\toprule\n" + " & ".join(header) +
        " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")


def md(header, rows):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join(
        "| " + " | ".join(r) + " |" for r in rows) + "\n"


def replies_tables(out):
    p = RESULTS / "replies_scores.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    modes = [m for m in NAMES if any(r["mode"] == m for r in rows)]
    seeds = sorted({r["seed"] for r in rows})
    # cases finished under every condition and seed
    full = None
    for m in modes:
        for s in seeds:
            ids = {r["id"] for r in rows if r["mode"] == m and r["seed"] == s}
            full = ids if full is None else full & ids
    full = full or set()
    hdr, trows, mrows = ["Condition"] + [h for _, h in METRICS], [], []
    for m in modes:
        cells = [NAMES[m]]
        for key, _ in METRICS:
            per_seed = []
            for s in seeds:
                v = [float(r[key]) for r in rows if r["mode"] == m and r["seed"] == s and r["id"] in full and r[key] != ""]
                if v:
                    per_seed.append(sum(v) / len(v))
            sd = stt.pstdev(per_seed) if len(per_seed) > 1 else 0.0
            cells.append(f"{f(stt.mean(per_seed))} $\\pm$ {f(sd)}" if per_seed else "--")
        trows.append(cells)
        mrows.append([c.replace(" $\\pm$ ", " ± ") for c in cells])
    cap = (f"Reply conditions on {len(full)} held-out test cases, mean $\\pm$ s.d. over {len(seeds)} generation "
           f"seed(s).")
    tex_table("replies_main", cap, hdr, trows)
    try:  # figure for the paper: style distance per condition, mean +- s.d. over seeds
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        means, sds, labels = [], [], []
        for m in modes:
            per_seed = []
            for s in seeds:
                v = [float(r["style_distance"]) for r in rows if r["mode"] == m and r["seed"] == s and r["id"] in full]
                if v:
                    per_seed.append(sum(v) / len(v))
            if per_seed:
                labels.append(NAMES[m].replace(" conversation only", " none").replace(" style profile", " profile"))
                means.append(stt.mean(per_seed))
                sds.append(stt.pstdev(per_seed) if len(per_seed) > 1 else 0)
        fig, ax = plt.subplots(figsize=(3.4, 1.9), dpi=200)
        yy = list(range(len(labels)))[::-1]
        ax.barh(yy, means, xerr=sds, color=["#9AA3B2" if l.startswith("C0") else "#2F6FBF" for l in labels],
                height=0.6, capsize=2)
        for y_, x_ in zip(yy, means):
            ax.text(x_ + 0.02, y_, f"{x_:.3f}", va="center", fontsize=7)
        ax.set_yticks(yy, labels, fontsize=7)
        ax.set_xlabel("Style distance to owner (lower = closer)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        (ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
        plt.savefig(ROOT / "paper" / "figures" / "style_distance.pdf")
        plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    out.append(f"## Main table: reply conditions ({len(full)} cases x {len(seeds)} seeds)\n\n" +
               md([h.replace(" $\\downarrow$", " (lower better)").replace(" $\\uparrow$", " (higher better)") for h in hdr],
                  mrows))

    def case_mean(m, key):
        by = {}
        for r in rows:
            if r["mode"] == m and r["id"] in full and r[key] != "":
                by.setdefault(r["id"], []).append(float(r[key]))
        return {k: sum(v) / len(v) for k, v in by.items()}
    sig_t, sig_m = [], []
    for m in modes:
        if m == "none":
            continue
        for key, h in METRICS:
            a, b = case_mean("none", key), case_mean(m, key)
            ids = sorted(set(a) & set(b))
            if len(ids) < 5:
                continue
            bs = paired_bootstrap([a[i] for i in ids], [b[i] for i in ids])
            wp = wilcoxon_p([b[i] - a[i] for i in ids])
            cells = [NAMES[m].split(" ")[0] + " $-$ C0", h, f(bs["diff"]), f"[{f(bs['ci_low'])}, {f(bs['ci_high'])}]",
                     "--" if wp is None else (f"{wp:.1e}" if wp < 1e-3 else f"{wp:.3f}")]
            sig_t.append(cells)
            sig_m.append([c.replace(" $-$ ", " - ").replace(" $\\downarrow$", "").replace(" $\\uparrow$", "") for c in cells])
    if sig_t:
        tex_table("replies_sig", "Differences from C0 (paired bootstrap 95\\% CI over cases; Wilcoxon signed-rank $p$).",
                  ["Comparison", "Metric", "Diff.", "95\\% CI", "$p$"], sig_t, "llccc")
        out.append("## Differences from C0\n\n" + md(["Comparison", "Metric", "Diff", "95% CI", "Wilcoxon p"], sig_m))


def simple(out, file, name, caption, cols, rename=None, title=None):
    p = RESULTS / file
    if not p.exists():
        return
    rows = read_csv(p)
    rename = rename or {}
    hdr = [rename.get(c, c) for c in cols]
    def cell(v):
        try:
            return f(float(v)) if v not in ("", None) else ""
        except ValueError:
            return esc(v)
    body = [[cell(r.get(c, "")) for c in cols] for r in rows]
    tex_table(name, caption, [esc(h) for h in hdr], body)
    out.append(f"## {title or caption}\n\n" + md([h.replace("\\$", "$") for h in hdr], [[c.replace("\\_", "_") for c in r] for r in body]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()
    if a.rerun:
        for cmd in (["run_offline.py"], ["run_retrieval.py"], ["run_tone.py"], ["run_commitments.py"],
                    ["run_replies.py", "--limit", "0", "--seeds", "3"], ["run_robustness.py", "--only", "hallucination"],
                    ["run_extraction.py", "--methods", "baseline,ocr_llm,vlm", "--split", "test"]):
            print(">>", " ".join(cmd))
            subprocess.run([sys.executable, str(ROOT / "eval" / cmd[0]), *cmd[1:]], cwd=ROOT)
    out = ["# Subtext - main results (generated by eval/reproduce.py)\n"]
    replies_tables(out)
    simple(out, "retrieval_metrics.csv", "retrieval", "Retrieval of the owner's real reply (mean over 3 query samples).",
           ["retriever", "recall@1_mean", "recall@5_mean", "recall@10_mean", "mrr_mean", "mrr_std", "ndcg@10_mean"],
           {"recall@1_mean": "R@1", "recall@5_mean": "R@5", "recall@10_mean": "R@10", "mrr_mean": "MRR",
            "mrr_std": "MRR s.d.", "ndcg@10_mean": "nDCG@10"})
    simple(out, "tone_summary.csv", "tone", "Tone classification on the held-out test messages.",
           ["method", "n", "accuracy", "macro_f1", "f1_neutral", "f1_friendly", "cost_usd_per_msg"],
           {"macro_f1": "Macro-F1", "f1_neutral": "F1 neutral", "f1_friendly": "F1 friendly", "cost_usd_per_msg": "US\\$/msg"})
    simple(out, "commitments_summary.csv", "commitments", "Commitment extraction on the held-out test messages.",
           ["method", "n", "commitment_precision", "commitment_recall", "commitment_f1", "macro_f1_all_kinds"],
           {"commitment_precision": "P", "commitment_recall": "R", "commitment_f1": "F1", "macro_f1_all_kinds": "Macro-F1"})
    p = RESULTS / "extraction_summary.csv"
    if p.exists():
        rows = [r for r in read_csv(p) if r.get("group", "overall") in ("overall", "", None) or "group" not in r]
        cols = [c for c in ("method", "screenshots", "f1", "cer", "sender_acc", "time_acc", "median_latency_ms",
                            "avg_cost_usd") if rows and c in rows[0]]
        if rows:
            from common import write_csv
            write_csv(RESULTS / "_extraction_overall.csv", rows)
            simple(out, "_extraction_overall.csv", "extraction", "Screenshot extraction (test set).", cols)
    simple(out, "human_eval_agreement.csv", "human_agreement", "Agreement between the two human raters.",
           ["criterion", "items", "quadratic_weighted_kappa", "spearman", "exact_agreement", "within_1", "cohen_kappa"],
           {"quadratic_weighted_kappa": "QWK", "exact_agreement": "Exact", "within_1": "$\\pm$1", "cohen_kappa": "$\\kappa$"})
    simple(out, "human_eval_summary.csv", "human_eval", "Human ratings of generated replies (mean of two raters).",
           ["condition", "items", "style_1to5_mean", "appropriate_1to5_mean", "invented_rate"])
    simple(out, "robustness_summary.csv", "robustness", "Robustness and safety tests.",
           ["suite", "condition", "n", "metric", "value"])
    simple(out, "preference_summary.csv", "preference", "Owner's blind preference, C4 vs C0.",
           ["owner", "c4_preferred", "c0_preferred", "same", "c4_win_rate", "sign_test_p"])
    (RESULTS / "main_table.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nWrote results/main_table.md and {TEX}")


if __name__ == "__main__":
    main()
