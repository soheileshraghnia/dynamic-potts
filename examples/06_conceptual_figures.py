"""Example 06 — Conceptual figures for the CPTSD manuscript (Figures 1 and 2).

Figure 1: the stability-change problem — PTSD and DSO as reciprocally
coupled systems whose processes coordinate into functional modes.
Figure 2: the theory-construction route from an evidence-informed overview to the dynamic
Potts framework (following Finnemann et al., 2026).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------
# Figure 1: stability-change problem (PTSD <-> DSO with mode coordination)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 4.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")

def box(x, y, w, h, text, fc, fontsize=9.5, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.09",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc, weight="bold")

# PTSD system
box(0.5, 3.0, 3.4, 2.0, "", "#1f4e79")
ax.text(2.2, 4.62, "PTSD system", ha="center", fontsize=11, color="white", weight="bold")
for k, t in enumerate(["re-experiencing", "avoidance", "hyperarousal (sense of threat)"]):
    ax.text(2.2, 4.28 - k * 0.42, "• " + t, ha="center", fontsize=8.6, color="white")

# DSO system
box(6.1, 3.0, 3.4, 2.0, "", "#7b3f61")
ax.text(7.8, 4.62, "DSO system", ha="center", fontsize=11, color="white", weight="bold")
for k, t in enumerate(["affective dysregulation", "negative self-concept", "relational disturbance"]):
    ax.text(7.8, 4.28 - k * 0.42, "• " + t, ha="center", fontsize=8.6, color="white")

# reciprocal coupling arrows
ax.add_patch(FancyArrowPatch((3.95, 4.25), (6.05, 4.25), mutation_scale=16,
                             arrowstyle="<->", color="#333333", lw=1.8))
ax.add_patch(FancyArrowPatch((6.05, 3.55), (3.95, 3.55), mutation_scale=16,
                             arrowstyle="<->", color="#333333", lw=1.8))
ax.text(5.0, 4.42, "reciprocal coupling", ha="center", fontsize=8.6, style="italic")
ax.text(5.0, 3.36, "(mode synchronisation)", ha="center", fontsize=8.6, style="italic")

# shared functional modes
mode_y, mode_names = 1.62, ["engaged", "mobilized", "shutdown"]
mode_cols = ["#4C9A2A", "#D1632C", "#3B67C4"]
for k, (nm, col) in enumerate(zip(mode_names, mode_cols)):
    x = 2.3 + k * 2.0
    box(x, 0.75, 1.7, 0.72, nm, col, fontsize=9.5)
    ax.add_patch(FancyArrowPatch((5.0, 2.95), (x + 0.85, 1.55), mutation_scale=11,
                                 arrowstyle="->", color=col, lw=1.1,
                                 connectionstyle="arc3,rad=0.18", alpha=0.75))
ax.text(5.0, 0.28, "shared nominal mode space: coherent configurations of the whole person",
        ha="center", fontsize=9, style="italic")

# context field
ax.add_patch(FancyArrowPatch((0.15, 1.1), (0.15, 3.4), mutation_scale=13,
                             arrowstyle="->", color="#666666", lw=1.6))
ax.text(0.06, 2.2, "contextual fields  a(t): triggers, conflict, fatigue, support",
        rotation=90, va="center", fontsize=8.2, color="#444444")
fig.suptitle("The stability–change problem: coherent modes with context-driven transitions",
             fontsize=11, y=0.99)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_stability_change.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 1 (conceptual) saved.")

# ------------------------------------------------------------------
# Figure 2: theory-construction route
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.4, 2.9))
ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")

steps = [
    ("EMA evidence\n(five identifiable reports;\nnarrative themes)", "#5b7fa6"),
    ("Theory construction\n(phenomena →\nassumptions → model)", "#5b7fa6"),
    ("Model selection\n(nine PNM families;\nnominal modes →\nPotts + dynamics)", "#8a6d3b"),
    ("Dynamic Potts\nspecification\n(H, π, kernels,\nschedules, ρ, a(t))", "#1f4e79"),
    ("Testable\npredictions\n(10 classes)", "#7b3f61"),
]
xs = [0.1, 2.55, 5.0, 7.45, 9.9]
w, h = 2.1, 2.1
for (txt, col), x in zip(steps, xs):
    ax.add_patch(FancyBboxPatch((x, 0.8), w, h, boxstyle="round,pad=0.10",
                                fc=col, ec="none"))
    ax.text(x + w / 2, 0.8 + h / 2, txt, ha="center", va="center",
            fontsize=8.3, color="white", weight="bold")
for x in xs[:-1]:
    ax.add_patch(FancyArrowPatch((x + w + 0.06, 1.85), (x + w + 0.29, 1.85),
                                 mutation_scale=15, arrowstyle="->", color="#333333", lw=1.7))
# feedback arrow
ax.add_patch(FancyArrowPatch((10.95, 0.72), (1.15, 0.72), mutation_scale=13,
                             arrowstyle="->", color="#999999", lw=1.3,
                             connectionstyle="arc3,rad=0.25"))
ax.text(6.0, 0.06, "empirical revision (theory-construction loop; Finnemann et al., 2026)",
        ha="center", fontsize=8.4, color="#666666", style="italic")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_theory_route.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 2 (route) saved.")
