# Revision log — 0.2.2 candidate (2026-12-23)

## Manuscript changes
- Made the energy sum explicitly over undirected edges counted once.
- Corrected the Ising relationship: q=2 Potts is exactly reparameterisable as Ising.
- Qualified the Blume–Capel comparison and clarified the role of category-specific fields.
- Added model-choice comparison with HMMs, latent Markov models, dynamic Bayesian networks, continuous state-space models, and mixed graphical models.
- Added a proof sketch for invariance/reversibility of asynchronous and random-permutation Gibbs schedules and stationarity of fixed sweeps.
- Clarified category-code comparability, directed-model limits, persistence, time-varying fields, EMA interval assumptions, identifiability, prespecified candidate edges, pseudo-AIC, missing data, and lack of an observation model.
- Corrected mean-field language: saddle-node, free-energy crossing, and disordered spinodal are distinct; finite heterogeneous networks do not inherit thermodynamic-limit thresholds.
- Corrected Figure 4 interpretation and replaced Figure 8 with the newly regenerated benchmark figure and current run values.
- Corrected reference metadata for Finnemann et al. (2026), Haslbeck & Waldorp (2020), Nicolao & Ostilli (2019), and added verified comparison sources.
- Removed author/rights-holder claims that cannot be confirmed; author and declaration fields remain explicit confirmation items.

## Software changes
- Added scalar-or-vector persistence input, with per-node vector support and validation.
- Added JSON-compatible persistence metadata.
- Added `FitResult.pseudo_aic` alias and clarified interpretation.
- Clarified `simulate_panel` as random asynchronous updates with replacement.
- Added five tests; total collected tests = 97.

## Files intentionally not finalized
- Author names/order, affiliations, corresponding author, CRediT, funding, acknowledgments, conflicts, AI declaration.
- Copyright holder and public software author metadata.
- Public repository URL and archival DOI.
- Target journal formatting and journal-specific submission declarations.
