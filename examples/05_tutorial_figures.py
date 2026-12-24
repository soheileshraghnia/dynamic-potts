"""Example 05 — Tutorial figures: walkthrough network, verification panel,
parameter recovery, and performance benchmarks for the tutorial paper.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamic_potts import (PottsModel, exact_distribution, fit_pseudo_likelihood,
                           fit_transition_pseudo_likelihood, simulate)
from dynamic_potts.diagnostics import lag_one_statistics

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------
# Figure T2: three-process walkthrough — trajectories + exact check
# ------------------------------------------------------------------
from matplotlib.colors import ListedColormap

names = ["attention", "affect", "action"]
J = np.array([[0.0, 0.6, 0.4],
              [0.6, 0.0, 0.5],
              [0.4, 0.5, 0.0]])
model = PottsModel([3, 3, 3], interaction_matrix=J, beta=1.1)
res = simulate(model, n_steps=30_000, burn_in=3_000, record_every=12,
               random_state=42)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.4),
                               gridspec_kw={"width_ratios": [1.45, 1.0]})
colors = ["#4C9A2A", "#D1632C", "#3B67C4"]
cmap = ListedColormap(colors)
ax1.imshow(res.states.T, aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
           interpolation="nearest")
ax1.set_yticks(range(3), names, fontsize=9)
ax1.set_xlabel("recorded time point", fontsize=9)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=ax1, ticks=[0.17, 0.5, 0.83],
                  fraction=0.04, pad=0.02)
cb.ax.set_yticklabels(["engaged", "mobilized", "shutdown"], fontsize=8)
ax1.set_title("(a) trajectories of the tutorial network", fontsize=10)

# exact vs simulated on the 27-configuration space
X, p, Z = exact_distribution(model)
index = {tuple(x): k for k, x in enumerate(X)}
counts = np.zeros(len(X))
for row in res.states:
    counts[index[tuple(row)]] += 1
phat = counts / counts.sum()
order = np.argsort(-p)[:8]
ax2.barh(np.arange(8) - 0.19, p[order], height=0.38, color="#555555", label="exact π")
ax2.barh(np.arange(8) + 0.19, phat[order], height=0.38, color="#3B67C4", label="simulated")
ax2.set_yticks(np.arange(8), [f"({x[0]},{x[1]},{x[2]})" for x in X[order]], fontsize=7.5)
ax2.invert_yaxis()
ax2.set_xlabel("probability", fontsize=9)
ax2.legend(fontsize=8, frameon=False)
ax2.set_title(f"(b) exact vs simulated (TV = {0.5*np.abs(phat-p).sum():.3f})", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_t2_tutorial_walkthrough.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Tutorial walkthrough figure saved.")

# ------------------------------------------------------------------
# Figure T5: parameter recovery (equilibrium PL and transition PL)
# ------------------------------------------------------------------
rng = np.random.default_rng(2026)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))

# (a) equilibrium recovery over 20 random networks
true_k, est_k = [], []
for s in range(20):
    rs = np.random.default_rng(100 + s)
    Jt = np.triu(rs.uniform(0.2, 0.9, size=(3, 3)), 1)
    Jt = Jt + Jt.T
    beta_t = float(rs.uniform(0.8, 1.6))
    m = PottsModel([3] * 3, interaction_matrix=Jt, beta=beta_t)
    X, p, _ = exact_distribution(m)
    data = X[rng.choice(len(X), size=5000, p=p)]
    fit = fit_pseudo_likelihood(m, data)
    for i in range(3):
        for j in range(i + 1, 3):
            true_k.append(beta_t * Jt[i, j]); est_k.append(fit.kappa[i, j])
axes[0].scatter(true_k, est_k, s=16, color="#3B67C4", alpha=0.75)
lims = [0, max(true_k) * 1.15]
axes[0].plot(lims, lims, "--", color="#555555", lw=1)
axes[0].set_xlabel("true  κ = β·J", fontsize=9)
axes[0].set_ylabel("estimated  κ̂", fontsize=9)
axes[0].set_title("(a) equilibrium PL: coupling recovery", fontsize=10)
corr = np.corrcoef(true_k, est_k)[0, 1]
axes[0].text(0.05, 0.92, f"r = {corr:.3f}", transform=axes[0].transAxes, fontsize=9)

# (b) transition recovery with persistence (parallel-generated data)
true_r, est_r = [], []
for s in range(6):
    rs = np.random.default_rng(500 + s)
    Jt = np.triu(rs.uniform(0.3, 0.8, size=(3, 3)), 1)
    Jt = Jt + Jt.T
    m = PottsModel([3] * 3, interaction_matrix=Jt, beta=1.0)
    rho_t = float(rs.uniform(0.3, 1.2))
    r = simulate(m, n_steps=8000, schedule="parallel", persistence=rho_t,
                 random_state=200 + s)
    fit = fit_transition_pseudo_likelihood(m, r.states, fit_rho=True)
    true_r.extend([rho_t] * 3)
    est_r.extend(list(fit.rho))
axes[1].scatter(true_r, est_r, s=22, color="#D1632C", alpha=0.8)
lims = [0, 1.6]
axes[1].plot(lims, lims, "--", color="#555555", lw=1)
axes[1].set_xlabel("true  ρ", fontsize=9)
axes[1].set_ylabel("estimated  ρ̂", fontsize=9)
axes[1].set_title("(b) transition PL: persistence recovery", fontsize=10)
corr2 = np.corrcoef(true_r, est_r)[0, 1]
axes[1].text(0.05, 0.92, f"r = {corr2:.3f}", transform=axes[1].transAxes, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_t5_recovery.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Equilibrium pseudo-likelihood recovery correlation: r = {corr:.3f}")
print(f"Transition pseudo-likelihood recovery correlation: r = {corr2:.3f}")
print("Recovery figure saved.")

# ------------------------------------------------------------------
# Figure T6: performance benchmarks
# ------------------------------------------------------------------
sizes = [5, 10, 20, 40, 80]
per_update_ms = []
for n in sizes:
    rs = np.random.default_rng(7)
    Jt = np.triu(rs.uniform(0.2, 0.7, size=(n, n)), 1)
    Jt = (Jt + Jt.T) * (rs.uniform(size=(n, n)) < 0.3)  # sparse-ish
    np.fill_diagonal(Jt, 0)
    Jt = np.triu(Jt, 1); Jt = Jt + Jt.T
    m = PottsModel([3] * n, interaction_matrix=Jt, beta=1.0)
    t0 = time.perf_counter()
    simulate(m, n_steps=5000, random_state=1)
    dt = (time.perf_counter() - t0) / 5000
    per_update_ms.append(dt * 1000)

fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(sizes, per_update_ms, "o-", color="#3B67C4", ms=5, lw=1.4)
ax.set_xlabel("network size N (q = 3, ~30% density)", fontsize=9)
ax.set_ylabel("ms per node update", fontsize=9)
ax.set_yscale("log")
ax.set_title("Simulation cost per asynchronous update", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_t6_benchmarks.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Benchmark figure saved.")

# save benchmark numbers for the paper
with open(os.path.join(FIG, "benchmarks.txt"), "w") as f:
    for n, ms in zip(sizes, per_update_ms):
        f.write(f"N={n}: {ms:.4f} ms per node update\n")
print("Benchmark numbers written.")
