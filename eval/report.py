"""Collect every results file into results/summary.md, plus charts for the slides.

    python eval/report.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1d2330", "#6b7385", "#e6e8ec"
NAMES = {"baseline": "B0 Tesseract + rules", "ocr_llm": "P1 OCR + LLM", "vlm": "V1 Direct VLM",
         "lexicon": "Keyword rules", "keywords": "Keyword rules", "zero_shot": "Zero-shot", "few_shot": "Few-shot",
         "few_shot_context": "Few-shot + context", "none": "C0 conversation only", "random": "C1 random examples",
         "rag": "C2 RAG", "profile": "C3 style profile", "rag_profile": "C4 RAG + profile"}


def read(name):
    p = RESULTS / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(rows, cols, headers=None):
    if not rows:
        return "_not run yet_\n"
    headers = headers or cols
    out = "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in cols) + " |\n"
    for r in rows:
        out += "| " + " | ".join(NAMES.get(str(r.get(c, "")), str(r.get(c, ""))) for c in cols) + " |\n"
    return out


def style_ax(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(labels, values, title, ylabel, path, fmt="{:.2f}", highlight=None):
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    colors = [SERIES[0] if l != highlight else SERIES[1] for l in labels]
    b = ax.bar(range(len(values)), values, 0.6, color=colors)
    for rect, v in zip(b, values):
        ax.text(rect.get_x() + rect.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([NAMES.get(l, l) for l in labels], color=INK, fontsize=9)
    style_ax(ax, title, ylabel)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    md = "# Subtext - Assignment 3 evaluation results\n\n"

    md += "## 1. Research question: personalised replies (C0-C4)\n\n"
    rep = read("replies_summary.csv")
    md += table(rep, ["mode", "cases", "style_distance", "authorship", "sim_to_real", "diversity", "relevance",
                      "consistency", "appropriateness", "median_latency_ms", "avg_cost_usd"],
                ["Condition", "Cases", "Style distance (lower better)", "Authorship", "Similarity to real reply",
                 "Diversity", "Relevance", "Consistency", "Appropriateness", "Median ms", "US$/request"])
    md += "\n**Each condition vs C0 (paired bootstrap, 95% CI)**\n\n"
    md += table(read("replies_vs_C0.csv"), ["comparison", "metric", "cases", "diff", "ci_low", "ci_high"])
    md += "\n**Owners' blind preference, C4 vs C0**\n\n"
    md += table(read("preference_summary.csv"), ["owner", "c4_preferred", "c0_preferred", "same", "c4_win_rate", "sign_test_p"])
    for metric, label in (("authorship", "Authorship probability (higher = more like the user)"),
                          ("style_distance", "Style distance (lower = closer to the user)")):
        vals = [(r["mode"], float(r[metric])) for r in rep if r.get(metric) not in (None, "")]
        if vals:
            bars([m for m, _ in vals], [v for _, v in vals], label, metric.replace("_", " "),
                 RESULTS / f"chart_replies_{metric}.png", highlight="rag_profile")
            md += f"\n![{metric}](chart_replies_{metric}.png)\n"

    md += "\n**No-API checks behind the research question**\n\n"
    md += table(read("offline_authorship.csv"), ["owners", "messages", "balanced_accuracy_mean", "balanced_accuracy_std",
                                                 "chance_level"],
                ["Owners", "Messages", "Authorship accuracy (5-fold)", "Std", "Chance"])
    md += "\n" + table(read("offline_retrieval.csv"), ["metric", "cases", "random_mean", "retrieved_mean", "diff", "ci_low",
                                                     "ci_high"],
                       ["Metric", "Cases", "Random examples", "Retrieved examples", "Difference", "CI low", "CI high"])
    md += "\n" + table(read("offline_profiles.csv"), ["owner", "messages", "typical_words", "language", "formality",
                                                    "starts_lowercase", "ends_full_stop", "favourite_emojis"])
    md += "\n## 2. Extraction (supporting component)\n\n"
    rel = read("extraction_reliability.csv")
    if rel:
        md += table(rel, ["method", "screenshots", "f1_successful_only", "cer_successful_only",
                          "sender_acc_successful_only", "time_acc_successful_only", "failure_rate_first_attempt",
                          "failures_after_retry"],
                    ["Method", "Screenshots", "F1", "CER", "Sender acc.", "Time acc.", "API failure rate (1st try)",
                     "Failures after retry"])
    else:
        ex = [r for r in read("extraction_summary.csv") if r["group"] == "all"]
        md += table(ex, ["method", "screenshots", "f1", "cer", "sender_acc", "time_acc", "schema_valid_rate",
                         "median_latency_ms", "avg_cost_usd"])
    md += "\n**Multi-screenshot merging**\n\n"
    md += table(read("merge_summary.csv"), ["method", "sets", "message_f1", "extra_or_duplicate_messages",
                                            "gap_detection_accuracy"])

    md += "\n## 3. Tone (supporting component)\n\n"
    md += table(read("tone_summary.csv"), ["method", "n", "accuracy", "macro_f1", "ambiguous_accuracy", "acc_confident",
                                           "acc_low_confidence", "share_low_confidence", "cost_usd_per_msg"],
                ["Method", "n", "Accuracy", "Macro-F1", "Ambiguous short msgs", "Acc. (confident)",
                 "Acc. (low confidence)", "Share low confidence", "US$/msg"])

    md += "\n## 4. Commitments (supporting component)\n\n"
    md += table(read("commitments_summary.csv"), ["method", "n", "commitment_precision", "commitment_recall",
                                                  "commitment_f1", "macro_f1_all_kinds", "cost_usd_per_message"])

    md += "\n## 5. Refinement\n\n"
    md += table(read("refine_summary.csv"), ["instruction", "n", "followed_rate", "meaning_kept_mean", "rule_check_pass"])

    md += "\n## 6. Agreement between annotators\n\n"
    for t in ("tone", "commitments", "extraction"):
        a = read(f"agreement_{t}.csv")
        if a:
            md += f"- {t}: " + ", ".join(f"{k} {v}" for k, v in a[0].items()) + "\n"

    md += "\n## 7. Error analysis\n\nFill the `cause` column in the *_errors.csv files (10+ rows per component).\n\n"
    for name in ("extraction_errors.csv", "tone_errors.csv", "commitments_errors.csv"):
        counts = {}
        for r in read(name):
            if r.get("cause"):
                counts[r["cause"]] = counts.get(r["cause"], 0) + 1
        md += f"**{name}**: " + (", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
                                 or "_causes not filled in yet_") + "\n\n"

    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
