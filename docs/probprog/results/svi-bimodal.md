# svi/bimodal

Two Gaussian modes: the variational methods (Pathfinder, sticking the landing, structured, flow and mixture guides, natural gradients) against the truth.

Run on 2026-11-14 at commit c0d668fe; seed 0, budget scale 1 (plans 2, rows 3, scalePercent 100), 3.3 s.

**Passed**: 1 method(s) agree with the analytic truth, 1 differ as expected; 0 reported

**Two Gaussian modes** (bimodal): multimodal, geometry, density, analytic, two-dimensional, discrete-latent

An equal mixture of two unit Gaussians at (-3, -3) and (3, 3): the target whose mode weights a single chain cannot find.

Truth (analytic): each coordinate is the even mixture of N(-3, 1) and N(3, 1): a closed-form normal mixture CDF.

Methods whose own `check` says they apply: nuts, hmc, rwm, mala, barker, slice, sgld, sghmc, mclmc, aies, chees, parallel-tempering, ensemble-slice, svi, ep, ep-multistart, vmp, gibbs, laplace, importance, svi-trace-graph, svi-trace-enum, svi-stl, svi-renyi, svi-structured, svi-mixture, svi-semi-implicit, svi-boosted, svi-forward-kl, svi-cubo, svi-f-divergence, svi-tail-adaptive, svi-deterministic, svi-discrete, svi-vimco, svi-natural, pathfinder, svgd. Not applicable: elliptical-slice (the prior of z is categorical, not normal or multivariateNormal); ep-grid (ep-grid needs scalar latents that a custom function reads (the hyperparameters to put on a grid), and the model has none); bp (belief propagation sums over finite discrete variables, and 'x' is continuous); em (observed nodes have no likelihood); tempered-smc (discrete latent nodes (z) prevent tempering); particle-filter (the model has no single scan); abc-smc (no observed nodes); conjugate (observed nodes have no likelihood); gaussian ('z' is categorical, not Gaussian); enumeration (observed nodes have no likelihood); chain (the model has no single scan); abc-rejection (no observed nodes); svi-relaxed (the discrete site z is a categorical); svi-straight-through (the discrete site z is a categorical); svi-conjugate-natural (observed nodes have no likelihood: the natural-gradient step needs observations to update a conjugate prior with (a density with no data has no posterior to find)); svi-graph (the model has no observed node: it is a density with no data, so there are no rows to take a minibatch of); svi-collapsed (the factor factor:x[0] is a gate that does not choose a categorical word by a discrete label (the Dirichlet rows of the components)).

| method | expectation | run | diagnostics | why |
| --- | --- | --- | --- | --- |
| svi-mixture | must agree | completed (1500 steps) | - | a two-component Gaussian mixture guide with its component enumerated starts its components on opposite sides of their centre and finds both modes |
| svi-stl | expected to differ | completed (1500 steps) | - | one Gaussian is mode-seeking: it settles on one of the two modes (or straddles them) and misses the other |

| method | quantity | mean | sd | mean error (sd) | mean z | sd ratio | KS | W1 (sd) | KL | ESS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svi-mixture | x[0] | 0.0806 | 3.28 | 0.0255 | 1.55 | 1.04 | 0.0422 | 0.0689 | 0.0383 | 4000 |
| svi-mixture | x[1] | -0.177 | 3.13 | -0.0559 | -3.58 | 0.989 | 0.0437 | 0.0564 | 0.0243 | 4000 |
| svi-stl | x[0] | 2.99 | 0.988 | 0.945 | 191 | 0.312 | 0.499 | 0.945 | 2.53 | 4000 |
