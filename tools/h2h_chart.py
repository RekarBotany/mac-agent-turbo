"""Head-to-head chart for the README: this repo vs MTPLX vs claude-code-local on one M3 Max.

Values are medians of the runs listed in the README's head-to-head section (each server alone,
same Anthropic Messages client, greedy, thinking off). Writes bench/h2h-light.png and bench/h2h-dark.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench")
SYSTEMS = ["this repo (qwen4, 6-bit)", "MTPLX", "claude-code-local"]
PANELS = [  # title, values per system, unit, lower is better
    ("Code", [151, 142, 44], "tok/s", False),
    ("English prose", [111, 91, 44], "tok/s", False),
    ("Arabic / Kurdish / French", [102, 64, 46], "tok/s", False),
    ("5 Claude Code tasks", [119, 261, 187], "s", True),
]
THEMES = {  # emphasis form: one accent hue for this repo, de-emphasis gray for context
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", accent="#257de0", context="#a3a3a3"),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", accent="#338ced", context="#6b6b6b"),
}


def bar(ax, y, v, h, color, xmax):
    """Horizontal bar with rounded corners (same style as speed_chart.py)."""
    r = xmax * 0.008
    ax.add_patch(FancyBboxPatch((0, y - h / 2), v, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=0, facecolor=color, mutation_aspect=0.07 / r))


for name, t in THEMES.items():
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 3.3), dpi=200, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    n = len(SYSTEMS)
    for ax, (title, vals, unit, lower) in zip(axes, PANELS):
        ax.set_facecolor(t["surface"])
        xmax = max(vals) * 1.32
        for i, v in enumerate(vals):
            y = n - 1 - i
            bar(ax, y, v, 0.5, t["accent"] if i == 0 else t["context"], xmax)
            ax.text(v + xmax * 0.025, y, f"{v} {unit}" if unit == "s" else f"{v}", va="center", ha="left",
                    fontsize=10, color=t["text"], fontweight="bold" if i == 0 else "normal")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title(title + (", seconds" if lower else f", {unit}"), loc="left", fontsize=9.5,
                     color=t["text"], pad=6)
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", colors=t["muted"], labelsize=8, length=0)
        ax.tick_params(axis="y", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels(SYSTEMS[::-1], fontsize=10, color=t["text"])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.suptitle("Qwen4-35B-A3B on one MacBook Pro M3 Max, each server alone", x=0.012, ha="left",
                 fontsize=13, color=t["text"], fontweight="bold")
    fig.text(0.012, 0.865, "Decode speed: greedy, same client and 12 prompts, higher is better. Claude Code: end-to-end time "
             "for the same 5 tasks, all solved by all three, lower is better.\nMedians of 3-5 runs. "
             "HumanEval (164 problems): 93.3% / 91.5% / not run.", ha="left", va="top", fontsize=8.5,
             color=t["muted"], linespacing=1.5)
    fig.subplots_adjust(left=0.165, right=0.975, top=0.66, bottom=0.09, wspace=0.16)
    fig.savefig(os.path.join(OUT, f"h2h-{name}.png"), facecolor=t["surface"])
    plt.close(fig)
print("ok")
