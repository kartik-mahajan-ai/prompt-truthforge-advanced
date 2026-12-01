"""Milestone 3 figures: the updated prompt workflow and the experiment charts.

    python code/make_m3_figures.py

Every number is read from test-data/m3/summary.json and test-data/m3/scale.json.
Writes docs/diagrams/6_m3_prompt_workflow.png and docs/charts/*.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
M3 = HERE / "test-data" / "m3"
DIAG, CHART = HERE / "docs" / "diagrams", HERE / "docs" / "charts"
CHART.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#E6E6E6"
S1, S2 = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated reference palette)
FILL = {"io": "#EEF1F4", "llm": "#FDE6DE", "check": "#E3EEF5", "decide": "#FFF2D9", "out": "#E4F2EA", "new": "#FDE6DE"}
EDGE = {"io": "#8A96A3", "llm": "#E4572E", "check": "#3A6B8C", "decide": "#D99A2B", "out": "#4C9A73", "new": "#E4572E"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def box(ax, x, y, w, h, text, kind="io", fs=9.5, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=FILL[kind], ec=EDGE[kind], lw=2.2 if kind == "new" else 1.5,
                                linestyle="--" if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label="", color=MUTED, lx=0, ly=0.14, dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color,
                                 linestyle="--" if dashed else "-"))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center", fontsize=8,
                color=color, style="italic")


def workflow():
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(7, 5.3, "Final prompt workflow (Milestone 3): P3 splits the question, then each part runs the verified pipeline",
            ha="center", fontsize=11, color=INK, weight="bold")
    box(ax, 1.0, 3.9, 1.6, 0.8, "User question\n+ documents", "io")
    box(ax, 3.1, 3.9, 1.9, 0.95, "P3 Decomposer\n(new, 2-shot)", "new", bold=True)
    box(ax, 3.1, 2.45, 1.9, 0.7, "parse + guard\n(1-3 parts)", "check", fs=8.5)
    ax.add_patch(FancyBboxPatch((4.55, 0.75), 9.25, 4.05, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="none", ec="#B8C0C8", lw=1.2, linestyle="--"))
    ax.text(9.2, 4.62, "for each part", ha="center", fontsize=9, color=MUTED, style="italic")
    box(ax, 5.6, 3.9, 1.6, 0.8, "Retrieve\n(BM25 top-5)", "check")
    box(ax, 7.5, 3.9, 1.6, 0.8, "Answerability\ngate", "decide")
    box(ax, 9.5, 3.9, 1.9, 0.95, "P1 Generator v3\n160 tokens", "llm", bold=True)
    box(ax, 11.7, 3.9, 1.8, 0.8, "keep first 3\ncomplete sentences", "check", fs=8.5)
    box(ax, 12.9, 2.5, 1.6, 0.9, "Verify: NLI\nAND MiniCheck\n(new)", "new", fs=8.5, bold=True)
    box(ax, 10.6, 2.5, 1.5, 0.75, "Router\n(rules)", "decide")
    box(ax, 8.4, 2.5, 1.9, 0.9, "P2 Corrector v3\n+ output guard", "llm", bold=True)
    box(ax, 6.2, 1.4, 1.7, 0.7, "Remove\nsentence", "decide")
    box(ax, 10.6, 1.2, 1.7, 0.7, "Keep sentence\n+ its source", "out")
    box(ax, 6.0, 2.6, 1.6, 0.7, "Not enough\nevidence", "decide", fs=8.5)
    box(ax, 1.4, 1.3, 2.3, 0.9, "Final answer: one block\nper part, each sentence\nwith its source", "out", bold=True, fs=8.5)
    arrow(ax, 1.8, 3.9, 2.15, 3.9)
    arrow(ax, 3.1, 3.42, 3.1, 2.8)
    arrow(ax, 4.05, 2.6, 4.8, 3.7, "parts", lx=-0.3)
    arrow(ax, 6.4, 3.9, 6.7, 3.9)
    arrow(ax, 8.3, 3.9, 8.55, 3.9, "yes", ly=0.2)
    arrow(ax, 7.3, 3.5, 6.4, 2.95, "no", lx=0.1)
    arrow(ax, 10.45, 3.9, 10.8, 3.9)
    arrow(ax, 12.3, 3.5, 12.7, 2.95)
    arrow(ax, 12.1, 2.5, 11.35, 2.5)
    arrow(ax, 9.85, 2.5, 9.35, 2.5, "rewrite", ly=0.2)
    arrow(ax, 10.6, 2.12, 10.6, 1.55, "supported", lx=0.55, ly=0)
    arrow(ax, 9.9, 2.15, 7.05, 1.45, "withhold", color="#D99A2B", lx=0.2, ly=0.15)
    ax.add_patch(FancyArrowPatch((8.9, 2.97), (12.4, 2.97), arrowstyle="-|>", mutation_scale=12, lw=1.2,
                                 color=MUTED, linestyle="--", connectionstyle="arc3,rad=-0.25"))
    ax.text(10.6, 3.12, "re-verify the rewrite", ha="center", fontsize=8, color=MUTED, style="italic")
    arrow(ax, 4.55, 1.3, 2.55, 1.3, "assemble", ly=0.17)
    for k, (kind, t) in enumerate([("llm", "LLM prompt"), ("new", "added in Milestone 3 (thick outline)"),
                                   ("check", "code / model check"), ("decide", "decision")]):
        ax.add_patch(FancyBboxPatch((0.2 + k * 3.5, 0.15), 0.28, 0.2, boxstyle="round,pad=0.01",
                                    fc=FILL[kind], ec=EDGE[kind], lw=2.2 if kind == "new" else 1.2))
        ax.text(0.58 + k * 3.5, 0.25, t, va="center", fontsize=8.5, color=MUTED)
    fig.savefig(DIAG / "6_m3_prompt_workflow.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(name, title, groups, series, ylabel, ymax=None, note=None):
    """Grouped bars, two series max, value labels on each bar, single y-axis."""
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    n = len(series)
    w = 0.36 if n == 2 else 0.55
    for i, (label, values, color) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * (w + 0.03) for g in range(len(groups))]
        bs = ax.bar(xs, values, w, color=color, label=label, edgecolor="white", linewidth=2, zorder=3)
        for b, v in zip(bs, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (ymax or max(values)) * 0.015, f"{v:g}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#B8B8B8")
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", weight="bold")
    if n > 1:
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    if note:
        fig.text(0.01, -0.02, note, fontsize=7.5, color=MUTED, ha="left", va="top")
    fig.savefig(CHART / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def charts():
    s = json.loads((M3 / "summary.json").read_text(encoding="utf-8"))
    e1 = s["e1_answer_length"]
    arms = [("v2_64", "P1 v2\n64 tokens\n(Milestone 2)"), ("v2_160", "P1 v2\n160 tokens"),
            ("v3_160", "P1 v3\n160 tokens"), ("v3_160_trim", "P1 v3, 160 tokens\n+ 3-sentence guard\n(final)")]
    bars("e1_answer_length.png", "E1  Answer generator: cut-off and over-long answers (of 20)",
         [a[1] for a in arms],
         [("cut off mid-sentence", [e1[a[0]]["cut_off"] for a in arms], S1),
          ("more than 3 sentences", [e1[a[0]]["over_three_sentences"] for a in arms], S2)],
         "answers (of 20)", ymax=22)
    e2 = s["e2_verifiers"]
    names = [("nli", "NLI\n(Milestone 2)"), ("minicheck", "MiniCheck\n(calibrated)"),
             ("lexical", "Word overlap"), ("nli_and_minicheck", "NLI AND\nMiniCheck (final)")]
    n = e2["own"]["n_claims"]
    bars("e2_verifiers.png", f"E2  Verifiers: sentences accepted as supported (of {n})",
         [x[1] for x in names],
         [("against the answer's own passages", [e2["own"][k] for k, _ in names], S1),
          ("against an unrelated question's passages", [e2["unrelated"][k] for k, _ in names], S2)],
         f"sentences (of {n})", ymax=n * 1.12,
         note="Higher blue is better; orange should be 0 (a sentence cannot be supported by an unrelated passage).")
    e3 = s["e3_decomposer"]
    bars("e3_decomposer.png", "E3  Question splitter P3: v1 vs v2 (final)",
         [f"two-part questions\nsplit correctly (of {e3['v1']['n_two_part']})",
          f"one-part questions\nleft whole (of {e3['v1']['n_one_part']})",
          f"outputs breaking the\nformat (of {e3['v1']['n']})"],
         [("P3 v1 (zero-shot)", [e3["v1"]["two_part_correct"], e3["v1"]["one_part_left_whole"],
                                 e3["v1"]["format_violations"]], S1),
          ("P3 v2 (rules + 2 examples)", [e3["v2"]["two_part_correct"], e3["v2"]["one_part_left_whole"],
                                          e3["v2"]["format_violations"]], S2)],
         "questions", ymax=22)
    sc_path = M3 / "scale.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        na, nu = sc["n_answerable"], sc["n_unanswerable"]
        keys = [("answerable_answered", f"answerable questions\nanswered (of {na})"),
                ("unanswerable_refused", f"unanswerable questions\nrefused (of {nu})"),
                ("answers_cut_off", "answers cut off\nmid-sentence")]
        bars("m2_vs_m3.png", "End to end through the Ask feature: Milestone 2 vs Milestone 3 settings",
             [k[1] for k in keys],
             [("Milestone 2 settings", [sc["m2"][k] for k, _ in keys], S1),
              ("Milestone 3 settings", [sc["m3"][k] for k, _ in keys], S2)],
             "questions", ymax=max(na, nu) * 1.15)


if __name__ == "__main__":
    workflow()
    charts()
    print("wrote", sorted(p.name for p in CHART.glob("*.png")), "+ 6_m3_prompt_workflow.png")
