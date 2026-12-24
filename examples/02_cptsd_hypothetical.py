"""Example 02 — A hypothetical CPTSD process network under the dynamic Potts
framework ("Complex by Nature" worked example).

Six momentary processes, each occupying one of three NOMINAL functional
modes (c0 = engaged, c1 = mobilized, c2 = shutdown).  Category-matching
couplings implement mode synchronisation within and between the PTSD and
DSO clusters.  Contextual fields (trigger exposure, interpersonal
conflict, fatigue, support) drive time-varying propensities.

IMPORTANT: this example is a *hypothetical operationalisation* for
illustration; the mode categories require construct validation before any
empirical use (see the companion manuscript).

Produces CPTSD-inspired illustrative figures: coherent configurations, context-driven
trajectories, mean-field bistability, descriptive stay probabilities, and an exact
cluster diagnostic enumerating all 3^6 = 729 configurations under the same three
identified-coupling conditions as the companion CPTSD manuscript. These outputs
are hypothetical and do not establish clinical validity, critical slowing, or
finite-network hysteresis.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamic_potts import (PottsModel, mean_field_potts, simulate, exact_distribution,
                           critical_beta_mf, spinodal_beta_mf, saddle_node_beta_mf)
from dynamic_potts.diagnostics import lag_one_statistics

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

MODES = ["engaged", "mobilized", "shutdown"]
NODES = ["ATT", "AFF", "ARO", "SEL", "REL", "ACT"]
LONG = {"ATT": "Attentional orientation", "AFF": "Affective tone",
        "ARO": "Physiological arousal", "SEL": "Self-evaluation",
        "REL": "Relational stance", "ACT": "Action tendency"}
# node order: 0 ATT, 1 AFF, 2 ARO, 3 SEL, 4 REL, 5 ACT
# PTSD cluster: ATT, ARO, ACT   DSO cluster: AFF, SEL, REL

names = ["ATT", "AFF", "ARO", "SEL", "REL", "ACT"]
J = np.zeros((6, 6))
def edge(i, j, w):
    J[i, j] = J[j, i] = w

# within-cluster synchronisation
edge(0, 2, 0.9)   # ATT - ARO
edge(0, 5, 0.8)   # ATT - ACT
edge(2, 5, 0.9)   # ARO - ACT
edge(1, 3, 0.9)   # AFF - SEL
edge(1, 4, 0.8)   # AFF - REL
edge(3, 4, 0.8)   # SEL - REL
# bridges between clusters (PTSD <-> DSO)
edge(0, 1, 0.5)   # ATT - AFF
edge(2, 4, 0.4)   # ARO - REL
edge(3, 5, 0.4)   # SEL - ACT
edge(0, 3, 0.3)   # ATT - SEL

model = PottsModel([3] * 6, interaction_matrix=J, beta=1.0)

# ---------------------------------------------------------------------
# Figure 3: network snapshots in three coherent regimes
# ---------------------------------------------------------------------
from dynamic_potts.visualization import plot_network_states

fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
import networkx as nx
G = nx.Graph()
for i, nm in enumerate(names):
    G.add_node(i)
for i in range(6):
    for j in range(i + 1, 6):
        if J[i, j] != 0:
            G.add_edge(i, j, weight=J[i, j])
pos = nx.spring_layout(G, seed=11)
colors = ["#4C9A2A", "#D1632C", "#3B67C4"]
regimes = {"engaged": [0]*6, "mobilized": [1]*6, "shutdown": [2]*6}
for ax, (rname, state) in zip(axes, regimes.items()):
    widths = [1 + 3 * d.get("weight", 1) for _, _, d in G.edges(data=True)]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#999999", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[colors[c] for c in state],
                           node_size=850, edgecolors="white", linewidths=1.5)
    for i, nm in enumerate(names):
        ax.text(*pos[i], nm, fontsize=8, ha="center", va="center",
                color="white", weight="bold")
    ax.set_title(f"coherent {rname} regime", fontsize=10)
    ax.axis("off")
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[k],
                      markersize=9, label=MODES[k]) for k in range(3)]
fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
           bbox_to_anchor=(0.5, -0.02), fontsize=9)
fig.suptitle("Six-process CPTSD network: three coherent mode configurations (hypothetical operationalisation)",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(os.path.join(FIG, "fig3_cptsd_regimes.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 3 saved.")

# ---------------------------------------------------------------------
# Figure 4: contextual field protocol and regime trajectories
# ---------------------------------------------------------------------
n_units = 24_000            # node updates
half = n_units // 2
# context protocol over blocks of node updates (each block = 3000 updates)
block = 3_000
n_blocks = n_units // block
contexts = []
for b in range(n_blocks):
    phase = b % 4
    fields = np.zeros((6, 3))
    if phase == 0:      # safe / supportive
        fields[3, 0] = 0.6; fields[4, 0] = 0.5; fields[5, 0] = 0.4
    elif phase == 1:    # trigger exposure
        fields[0, 1] = 0.9; fields[2, 1] = 0.8; fields[5, 1] = 0.5
    elif phase == 2:    # interpersonal conflict
        fields[1, 1] = 0.8; fields[3, 1] = 0.7; fields[4, 1] = 0.8
    else:               # fatigue / depletion
        fields[2, 2] = 0.8; fields[5, 2] = 0.7; fields[1, 2] = 0.5
    contexts.append(fields)

fields_schedule = []
for b in range(n_blocks):
    fields_schedule.extend([contexts[b]] * block)

res = simulate(model, n_steps=n_units, schedule="random", burn_in=0,
               record_every=40, fields_schedule=fields_schedule, random_state=7)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.6, 5.2), sharex=True,
                               gridspec_kw={"height_ratios": [1.0, 2.4], "hspace": 0.08})
# context bar
phase_names = ["support", "trigger", "conflict", "fatigue"]
phase_colors = ["#4C9A2A", "#D1632C", "#8E5BA8", "#3B67C4"]
for b in range(n_blocks):
    ax1.axvspan(b * block / 40, (b + 1) * block / 40, color=phase_colors[b % 4], alpha=0.55, lw=0)
    if b % 4 == 0:
        ax1.text(b * block / 40 + block / 80, 0.5, phase_names[b % 4],
                 ha="center", va="center", fontsize=8, rotation=90, color="white", weight="bold")
    else:
        ax1.text(b * block / 40 + block / 80, 0.5, phase_names[b % 4],
                 ha="center", va="center", fontsize=8, rotation=90, color="white")
ax1.set_yticks([]); ax1.set_ylim(0, 1)
ax1.set_ylabel("context", fontsize=9)
# trajectories
from matplotlib.colors import ListedColormap
cmap = ListedColormap(colors)
# Keep all 600 recorded points so that the context bars (one unit per
# 40-update recording interval) align exactly with the trajectory heatmap.
data = res.states
im = ax2.imshow(data.T, aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
                interpolation="nearest")
ax2.set_yticks(range(6), [f"{LONG[n]}" for n in names], fontsize=8)
ax2.set_xlabel("recorded time point (40 node updates per point)", fontsize=9)
cb = fig.colorbar(im, ax=ax2, ticks=[0, 1, 2], pad=0.012, fraction=0.03)
cb.ax.set_yticklabels(MODES, fontsize=8)
fig.suptitle("Simulated momentary trajectories under a rotating contextual protocol", fontsize=10.5)
fig.savefig(os.path.join(FIG, "fig4_context_trajectories.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 4 saved.")

# dwell/stay statistics by phase (evidence of regime entrainment)
stats = lag_one_statistics(res.states)
print("stay probabilities per process:", np.round(stats["stay_prob"], 3))

# ---------------------------------------------------------------------
# Figure 5: mean-field bistability for q=3 (not finite-network hysteresis)
# ---------------------------------------------------------------------
# The exact mean-field equation for a fully connected, zero-field Potts model
# has two stable fixed points in the q=3 bistability window. This branch plot
# is a theoretical reference; it is not evidence of hysteresis in the six-node
# heterogeneous network.
bc3, sp3, sn3 = critical_beta_mf(3), spinodal_beta_mf(3), saddle_node_beta_mf(3)
betas = np.linspace(1.5, 3.3, 61)
low_branch = np.full_like(betas, np.nan, dtype=float)
high_branch = np.full_like(betas, np.nan, dtype=float)
for k, b in enumerate(betas):
    sols = mean_field_potts(float(b), 3)
    lows = [z for z in sols if z < 0.5]
    highs = [z for z in sols if z >= 0.5]
    # The disordered branch is locally stable only up to its spinodal.
    # Do not display the continuation beyond that point as a stable branch.
    if lows and b <= sp3 + 1e-12:
        low_branch[k] = min(lows)
    if highs:
        high_branch[k] = max(highs)

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(betas, low_branch, "o-", color="#3B67C4", ms=3, lw=1.2,
        label="disordered branch (stable to spinodal)")
ax.plot(betas, high_branch, "o-", color="#D1632C", ms=3, lw=1.2,
        label="ordered branch (metastable below βc)")
ax.axvline(sn3, color="#D1632C", ls=":", lw=0.9, label=f"saddle-node = {sn3:.3f}")
ax.axvline(bc3, color="#555555", ls=":", lw=1.2, label=f"mean-field βc = {bc3:.3f}")
ax.axvline(sp3, color="#888888", ls="--", lw=1.0, label=f"disordered spinodal = {sp3:.1f}")
ax.set_xlabel("alignment  β", fontsize=10)
ax.set_ylabel("reference-category occupancy z", fontsize=10)
ax.legend(fontsize=7.5, frameon=False)
ax.set_title("Mean-field bistability window for the q=3 Potts model", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig5_meanfield_bistability.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 5 saved: mean-field bistability, not simulated network hysteresis.")

# ---------------------------------------------------------------------
# Figure 6: descriptive lag-one stay probability across coupling values
# ---------------------------------------------------------------------
beta_grid = np.round(np.linspace(0.5, 3.0, 9), 3)
stays = []
for b in beta_grid:
    m = PottsModel([3] * 6, interaction_matrix=J, beta=b)
    r = simulate(m, n_steps=12_000, burn_in=2_000, record_every=4,
                 random_state=int(b * 100))
    s = lag_one_statistics(r.states)["stay_prob"]
    stays.append(float(np.mean(s)))
stays = np.array(stays)

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(beta_grid, stays, "o-", color="#3B67C4", ms=4, lw=1.4)
ax.axvline(critical_beta_mf(3), color="#555555", ls=":", lw=1.2,
           label=f"normalized MF reference βc = {critical_beta_mf(3):.3f}")
ax.set_xlabel("alignment  β", fontsize=10)
ax.set_ylabel("mean lag-one stay probability", fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.set_title("Descriptive stay probability across alignment values", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_critical_slowing.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figure 6 saved.")

# ---------------------------------------------------------------------
# Figure 7: exact cluster coherence, conditional agreement, and dissociation
# This reproduces the exact enumeration used for the companion CPTSD article's
# Figure 8. All 3^6 = 729 states are enumerated; no Monte Carlo simulation is
# used for this figure.
# ---------------------------------------------------------------------

ptsd_nodes = [0, 2, 5]  # attention, arousal, action
dso_nodes = [1, 3, 4]  # affect, self-evaluation, relational stance
bridges = [(0, 1), (2, 4), (3, 5), (0, 3)]
conditions = [
    ("Weak overall", 0.5, 0.25),
    ("Weak bridges", 2.0, 0.25),
    ("Strong bridges", 2.0, 1.5),
]

def exact_cluster_metrics(kappa_w, kappa_b):
    """Exact probabilities under zero fields for all 729 configurations."""
    Jc = np.zeros((6, 6), dtype=float)
    for cluster in (ptsd_nodes, dso_nodes):
        for pos, i in enumerate(cluster):
            for j in cluster[pos + 1:]:
                Jc[i, j] = Jc[j, i] = kappa_w
    for i, j in bridges:
        Jc[i, j] = Jc[j, i] = kappa_b
    mc = PottsModel([3] * 6, interaction_matrix=Jc, beta=1.0)
    Xc, pc, Zc = exact_distribution(mc)
    ptsd_coherent = np.all(Xc[:, ptsd_nodes] == Xc[:, ptsd_nodes[:1]], axis=1)
    dso_coherent = np.all(Xc[:, dso_nodes] == Xc[:, dso_nodes[:1]], axis=1)
    both_coherent = ptsd_coherent & dso_coherent
    same_mode = Xc[:, ptsd_nodes[0]] == Xc[:, dso_nodes[0]]
    p_both = float(pc[both_coherent].sum())
    p_agree = float(pc[both_coherent & same_mode].sum() / p_both)
    p_dissociated = float(pc[both_coherent & ~same_mode].sum())
    return {
        "ptsd_coherence": float(pc[ptsd_coherent].sum()),
        "dso_coherence": float(pc[dso_coherent].sum()),
        "both_coherent": p_both,
        "conditional_agreement": p_agree,
        "dissociated": p_dissociated,
        "partition_function": float(Zc),
    }

metrics = []
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
# Panel A: the three conditions reported in the companion CPTSD article.
x = np.arange(len(conditions)); width = 0.23
for name, kw, kb in conditions:
    vals = exact_cluster_metrics(kw, kb)
    metrics.append((name, kw, kb, vals))
ptsd_vals = [m[3]["ptsd_coherence"] for m in metrics]
dso_vals = [m[3]["dso_coherence"] for m in metrics]
agree_vals = [m[3]["conditional_agreement"] for m in metrics]
axes[0].bar(x - width, ptsd_vals, width, color="#D1632C", label="PTSD-cluster coherence")
axes[0].bar(x, dso_vals, width, color="#3B67C4", label="DSO-cluster coherence")
axes[0].bar(x + width, agree_vals, width, color="#4C9A2A", hatch="//", label="Conditional cross-cluster agreement")
axes[0].axhline(1/9, color="#666666", ls="--", lw=1, label="Chance coherence (1/9)")
axes[0].axhline(1/3, color="#888888", ls=":", lw=1, label="Chance agreement (1/3)")
axes[0].set_xticks(x, [f"{name}\nκw={kw:g}, κb={kb:g}" for name, kw, kb in conditions], fontsize=8)
axes[0].set_ylim(0, 1.08)
axes[0].set_ylabel("Exact probability")
axes[0].set_title("A. Three coupling conditions")
axes[0].legend(fontsize=7.0, frameon=False, loc="upper left")
for xpos, vals in zip(x, metrics):
    v = vals[3]
    for xx, yy in [(xpos-width, v["ptsd_coherence"]), (xpos, v["dso_coherence"]), (xpos+width, v["conditional_agreement"])]:
        axes[0].text(xx, yy + 0.018, f"{yy:.2f}", ha="center", va="bottom", fontsize=7.5)

# Panel B: exact parameter sweep. With zero fields, conditional agreement is
# governed by total bridge coupling (B=4*kappa_b), whereas within-cluster
# coupling changes how often both clusters are coherent.
bridge_grid = np.linspace(0, 1, 21)
curves = {}
for kw in (2.0, 0.5):
    ag, dis = [], []
    for kb in bridge_grid:
        v = exact_cluster_metrics(kw, float(kb))
        ag.append(v["conditional_agreement"])
        dis.append(v["dissociated"])
    curves[kw] = (np.asarray(ag), np.asarray(dis))
axes[1].plot(bridge_grid, curves[2.0][0], color="#4C9A2A", lw=2, label="Conditional agreement, κw=2")
axes[1].plot(bridge_grid, curves[0.5][0], color="#4C9A2A", marker="o", ms=3, mfc="white", lw=0,
             label="Conditional agreement, κw=0.5 (coincides)")
axes[1].plot(bridge_grid, curves[2.0][1], color="#333333", ls="--", lw=1.7,
             label="Dissociated configurations, κw=2")
axes[1].plot(bridge_grid, curves[0.5][1], color="#333333", ls="-.", lw=1.7,
             label="Dissociated configurations, κw=0.5")
axes[1].axhline(1/3, color="#888888", ls=":", lw=1)
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 1.02)
axes[1].set_xlabel("Coupling per bridge κb (four bridges; B=4κb)")
axes[1].set_ylabel("Exact probability")
axes[1].set_title("B. Bridge versus within-cluster coupling")
axes[1].legend(fontsize=7.0, frameon=False, loc="center right")
fig.suptitle("Exact cluster coherence and PTSD–DSO mode dissociation (729 configurations)", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, "fig7_cluster_diagnostics.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

print("Exact CPTSD cluster enumeration (matches companion article Figure 8):")
for name, kw, kb, v in metrics:
    print(f"{name:>14} (kappa_w={kw:g}, kappa_b={kb:g}): "
          f"P(PTSD coherent)={v['ptsd_coherence']:.3f}; "
          f"P(DSO coherent)={v['dso_coherence']:.3f}; "
          f"P(both coherent)={v['both_coherent']:.3f}; "
          f"P(agreement | both coherent)={v['conditional_agreement']:.3f}; "
          f"P(dissociated)={v['dissociated']:.3f}")

print("\nAll CPTSD example figures generated.")
