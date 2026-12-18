import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

stages = [
    ("llama.cpp, plain decoding", 55),
    ("llama.cpp + MTP drafting", 81),
    ("llama.cpp + this repo's patches", 108),
    ("oMLX, adaptive MTP (8-bit)", 136),
    ("+ 6-bit, pruned draft vocab, M3 Max tuning", 143),
    ("+ DFlash2 block drafter (default qwen4)", 153),
    ("+ 4-bit expert gate/up (qwen4-fast)", 179),
]
themes = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", bar="#257de0"),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333", bar="#338ced"),
}
for name, t in themes.items():
    fig, ax = plt.subplots(figsize=(9, 4.3), dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    n = len(stages); h = 0.62
    for i, (label, v) in enumerate(stages):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((0, y - h / 2), v, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    linewidth=0, facecolor=t["bar"], mutation_aspect=0.05))
        ax.text(v + 2, y, f"{v}", va="center", ha="left", fontsize=10.5, color=t["text"], fontweight="bold" if i == n - 1 else "normal")
    ax.set_yticks(range(n)); ax.set_yticklabels([s[0] for s in stages][::-1], fontsize=10, color=t["text"])
    ax.set_xlim(0, 200); ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=t["muted"], labelsize=9, length=0); ax.tick_params(axis="y", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("decode speed on code, tokens/s (greedy, 600-token answer)", color=t["muted"], fontsize=9)
    fig.suptitle("Qwen4-35B-A3B on a MacBook Pro M3 Max: 55 to 179 tok/s", x=0.02, ha="left", fontsize=13, color=t["text"], fontweight="bold")
    fig.text(0.02, 0.885, "Same machine and abliterated weights; the 6-bit and 4/6/8 builds score the same as 8-bit on HumanEval (91-93%)",
             ha="left", fontsize=8.5, color=t["muted"])
    fig.subplots_adjust(left=0.35, right=0.97, top=0.80, bottom=0.14)
    fig.savefig(f"bench/speed-{name}.png", facecolor=t["surface"])
    plt.close(fig)
print("ok")
