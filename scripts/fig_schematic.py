#!/usr/bin/env python3
"""Illustrative robustness curve for the framework section (schematic, no data)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DUSK, LAV, ROSE, CORAL, BRONZE = "#355070", "#6D597A", "#B56576", "#E56B6F", "#EAAC8B"
INK = "#2A2A35"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 12, "axes.labelsize": 13, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#B8B8C0",
    "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#D9D9E0", "grid.linewidth": 0.6, "grid.alpha": 0.5,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

gmax, gmin, mid, steep = 0.98, 0.27, 0.55, 7.0
tau = 0.70

def g(e):
    return gmin + (gmax - gmin) / (1.0 + np.exp(steep * (e - mid)))

e = np.linspace(0, 1, 500)
gv = g(e)
beta = mid + np.log((gmax - gmin) / (tau - gmin) - 1.0) / steep

fig, ax = plt.subplots(figsize=(8.2, 2.75))

ax.fill_between(e, 0, gv, color=DUSK, alpha=0.12, lw=0)
ax.plot(e, gv, color=DUSK, lw=2.5, zorder=6)

# threshold line tau
ax.axhline(tau, color=INK, lw=1.0, ls=(0, (5, 4)), alpha=0.5, zorder=3)
ax.text(0.008, tau + 0.03, r"$\tau$", fontsize=13, color=INK, va="bottom")

# breakdown point
ax.plot([beta, beta], [0, tau], color=CORAL, lw=1.6, ls=(0, (3, 3)), zorder=4)
ax.plot([beta], [tau], marker="o", color=CORAL, ms=8.5, zorder=7, mec="white", mew=1.3)

ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.04)
ax.set_xlabel(r"perturbation magnitude $\varepsilon$")
ax.set_ylabel(r"agreement $g_A(\varepsilon)$")
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticks([0, 0.5, 1.0])

# area annotation (inside the shaded region, lower-left)
ax.text(0.045, 0.30,
        "area under the curve\n" r"$=\ \mathcal{R}_A$ (robustness score)",
        fontsize=12, color=INK, ha="left", va="center", linespacing=1.3)

# breakdown annotation (use the upper-right space, arrow to the dot)
ax.annotate("breakdown point " r"$\beta_A(\tau)$",
            xy=(beta, tau), xytext=(beta + 0.06, 0.90),
            fontsize=12, color=CORAL, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.9, alpha=0.7))

# endpoint floor annotation (fills the right side above the floor)
ax.annotate(r"$g_A(\varepsilon_{\max})$",
            xy=(1.0, g(1.0)), xytext=(0.86, g(1.0) + 0.20),
            fontsize=12, color=INK, ha="left",
            arrowprops=dict(arrowstyle="-", color="#9A9AA6", lw=0.9))

fig.tight_layout(pad=0.3)
outdir = Path("/home/claude/fig_schematic_out")
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "fig_curve_schematic.pdf")
fig.savefig(outdir / "fig_curve_schematic.png")
plt.close(fig)
print(f"breakdown beta = {beta:.3f}; aspect {8.2/2.75:.2f}")
