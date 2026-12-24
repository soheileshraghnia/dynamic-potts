"""Example 03 — A non-clinical application: categorical opinion coordination
in a team deciding between three unordered courses of action.

Nodes are team members; states are the currently favoured option
(A / B / C — nominal, no ordering assumed); matching couplings capture
mutual influence toward agreement; fields capture option-specific
informational advantage.  This illustrates the domain-generality of the
framework: nothing in the machinery is clinical.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamic_potts import PottsModel, fit_pseudo_likelihood, simulate
from dynamic_potts.visualization import plot_trajectories

FIG = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# a five-member team: two entrenched subgroups and a floater
names = ["Ana", "Ben", "Cara", "Dan", "Eli"]
J = np.array([
    [0.0, 0.9, 0.2, 0.1, 0.5],
    [0.9, 0.0, 0.3, 0.2, 0.4],
    [0.2, 0.3, 0.0, 0.9, 0.4],
    [0.1, 0.2, 0.9, 0.0, 0.5],
    [0.5, 0.4, 0.4, 0.5, 0.0],
])
# option B has an informational advantage for two members
a = np.zeros((5, 3))
a[0, 1] = 0.4; a[4, 1] = 0.5

model = PottsModel([3] * 5, interaction_matrix=J, external_fields=a, beta=1.4)

res = simulate(model, n_steps=60_000, burn_in=6_000, record_every=25,
               schedule="random", random_state=31)

fig = plot_trajectories(res, node_names=names,
                        title="Opinion trajectories in a five-member team (three unordered options)")
fig.savefig(os.path.join(FIG, "fig_case2_opinions.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# consensus episodes: fraction of time all members share one option
agree = (res.states == res.states[:, :1]).all(axis=1).mean()
print(f"Team-consensus time fraction: {agree:.3f}")

# pseudo-likelihood recovery from simulated snapshots (estimation demo)
rng = np.random.default_rng(3)
from dynamic_potts import exact_distribution
X, p, _ = exact_distribution(model)
data = X[rng.choice(len(X), size=4000, p=p)]
fit = fit_pseudo_likelihood(model, data)
print("PL estimate of beta*J (true 1.4*J):")
print(np.round(fit.kappa, 2))
print(f"edge A-B: true {1.4*0.9:.3f}, estimated {fit.kappa[0,1]:.3f}")
print("Figure (case study 2) saved.")
