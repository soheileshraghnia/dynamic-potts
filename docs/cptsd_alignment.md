# CPTSD companion example: code-to-manuscript alignment

**Scope.** This note maps the hypothetical CPTSD-inspired example in `examples/02_cptsd_hypothetical.py` to the current manuscript “Complex by Nature, Momentary by Design”. It is a software reproducibility note, not a clinical validation report.

## Six-process topology

Node order: `ATT` (attentional orientation), `AFF` (affective tone), `ARO` (physiological arousal), `SEL` (self-evaluation), `REL` (relational stance), `ACT` (action tendency). PTSD cluster: `(ATT, ARO, ACT)`; DSO cluster: `(AFF, SEL, REL)`. The six within-cluster weights are ATT–ARO=.9, ATT–ACT=.8, ARO–ACT=.9, AFF–SEL=.9, AFF–REL=.8, SEL–REL=.8. The four bridge weights are ATT–AFF=.5, ARO–REL=.4, SEL–ACT=.4, ATT–SEL=.3. The trajectory illustration uses β=1, no persistence (ρ=0), and three hypothetical nominal labels: engaged, mobilized, shutdown.

## Context-driven trajectory (tutorial Figure 2; companion manuscript Figure 5)

The script performs 24,000 random-order asynchronous node updates, in eight blocks of 3,000 updates (two cycles of support, trigger exposure, interpersonal conflict, and fatigue), records every 40 updates, and uses seed 7. Category-specific fields by block are: support: SEL→engaged .6, REL→engaged .5, ACT→engaged .4; trigger: ATT→mobilized .9, ARO→mobilized .8, ACT→mobilized .5; conflict: AFF→mobilized .8, SEL→mobilized .7, REL→mobilized .8; fatigue: ARO→shutdown .8, ACT→shutdown .7, AFF→shutdown .5. Under this run, per-process lag-one stay probabilities are `[.459, .462, .456, .464, .441, .452]` in node order, matching the manuscript's reported range .441–.464. Initial state is left to the package's seeded default; no participant data are used.

## Exact cluster diagnostic (tutorial Figure 5; companion manuscript Figure 8)

For this diagnostic the script does **not** use Monte Carlo. It enumerates all `3^6=729` states with zero fields and uniform identified coupling products κw on the six within-cluster edges and κb on each of four bridges.

| Condition | κw | κb | P(PTSD coherent) | P(DSO coherent) | P(both coherent) | P(agreement given both coherent) | P(dissociated) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Weak overall | .5 | .25 | .280 | .280 | .0813 | .576 | .0345 |
| Weak bridges | 2.0 | .25 | .903 | .903 | .8168 | .576 | .3462 |
| Strong bridges | 2.0 | 1.5 | .977 | .977 | .9570 | .995 | .00472 |

“Coherent” means that all three nodes within a cluster share the same category. “Dissociated” means both clusters are internally coherent but occupy different categories. Conditional agreement is the probability that the two coherent clusters match given that both are coherent. These are exact implications of the specified model, not estimates from patients.

## Distinguish from estimator-recovery examples

`examples/05_tutorial_figures.py`, `tests/test_validation.py`, and Figure 7 of the tutorial use synthetic panels generated from known parameters to exercise the estimators. These checks are generic software tests; they do not estimate or validate CPTSD parameters. The CPTSD manuscript's Section 10.2 explicitly identifies parameter recovery as future work.

## A cross-document item to resolve before publication

The CPTSD manuscript's Appendix B currently states that the contextual simulation's coupling matrix, field magnitudes, alignment, persistence, initialization, and seed are listed there, but the current appendix text does not spell out all of those settings. The tutorial's code now documents the matrix, context protocol, update count, recording interval, seed, and default-initialization behavior. To make the manuscript independently reproducible, either add the complete configuration to the CPTSD article's Appendix B or revise the claim and link the archived script. The CPTSD article also says its own repository does not yet include the full simulation configurations for Figures 5 and 7; that statement can remain true only if this tutorial archive is clearly presented as a separate, complementary code source.
