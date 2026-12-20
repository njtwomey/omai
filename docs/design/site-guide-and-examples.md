# The site: a Guide, structured examples, a reference

Written 2026-12-20 with the owner. It replaces the apps item of the December 2026 series (after the API fixes, the new
models in use and the open defects). One agent at a time, in stages, each merged into local `main` before the next.

## 1. What changes and why

The library is large (72 engine domains) and the site shows it the way it was built: 207 gallery recipes in 27 sections,
about 50 proof-of-concept pages, and 34 checked example programs that the site only uses on its front page. Someone
new has no way in. The site gets three parts, each with one job, and the proof-of-concept app becomes a scratchpad.

| Part      | Job                                                               | Made of                                                                 |
| --------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Guide     | learn the library, step by step, then tour every principal domain | short pages, each running a small piece of code live                    |
| Examples  | complete worked problems, still and then interactive              | the programs in `examples/`, regrouped by domain                        |
| Reference | look things up                                                    | the generated API docs, and the gallery regrouped as a render reference |

## 2. Proof of concept: disposable

The proof-of-concept app (`apps/pocs`) was always the owner's workbench, for seeing how things work, never for
outside use. It stays as that: nothing is migrated from it, it meets no page standard, and pages are deleted when they
stop being useful, without sign-off. Its smoke tests are dropped; only its type check stays in the checks, so it cannot
hold up a merge. The site does not link to it.

## 3. Examples

The examples are the programs already in `examples/` (each a `main.tsx` with a figure and a tape, checked by
`make readme-examples-check`).

**Grouped by domain.** Folders mirror the engine's domains, so an example sits where its model's code lives, and each
family has a short index page:

```
examples/svm/classification/   examples/svm/regression/   examples/svm/anomaly/
examples/trees/classification/ examples/trees/importance/ examples/ensembles/bart/
examples/timeseries/forecast/  examples/timeseries/backtest/
examples/search/maze/          examples/rl/qlearning/      examples/agents/bandit/
```

The current 34 move into these groups; gaps are filled so each Guide tour page (section 4) has at least one example.

**Still, then interactive.** On the site an example opens on its SVG still (the README's figure). Below it the same
`main.tsx` runs live in the browser on one player. The example contract already allows it (`View` takes a step and
a colour mode; `live()` exists).

**Controls from the model's own options.** An example names a few hyperparameters (`kernel`, `C`, `gamma` for the
SVM). The controls are made from the estimator's option table (ranges, defaults, descriptions), so nothing is declared
twice; changing one reruns the example live. Free numbers with round defaults, few per example.

**Linked to the renderings.** Each example lists the render parts its figure uses, each linking to its entry in the
render reference: from "this figure" to "how it is built".

## 4. Guide

Parts 1 to 3 are a ladder, read in order. Parts 4 to 8 are a tour: one page per principal domain, each assuming only
part 2, each pointing to one or two examples and the API docs. Every page runs its code live, shows the code that ran
(`// region` snippets, never a copy), has one figure, and ends with what to try next.

**Part 1. Start**
1. Tensors and randomness: `tensor`, `random` keys, `context`.
2. Datasets that carry their truth: `datasets`, `data`, `data-check`.

**Part 2. Fit and watch**
3. Fit, predict, score: one estimator (`linear`), its options (`space`).
4. Watch it train: `withObservables`, the tape (`trace`), exposition records.
5. Sessions: pause, go back, fork, probe.
6. Validate and tune: `learn/model-selection` (cross-validation, curves per fold), `metrics`, `tune`.
7. Draw it: the figure spec, the player, linked figures (render).

**Part 3. Under the hood**
8. Automatic differentiation: `grad`, `jvp`/`vjp`, what `checkPrimitive` checks (`autodiff`).
9. One model, many solvers: the same logistic regression by gradient descent, Newton, L-BFGS and SGD (`optim`,
`losses`), their tapes side by side.
10. Write your own model (`estimator`; the custom-model example).

**Part 4. Learning from data**
11. Linear models and GLMs (`linear`).
12. Trees and ensembles (`trees`, `ensembles`).
13. Kernels and SVMs (`kernels`, `kernel-methods`, `svm`).
14. Clustering and mixtures (`cluster`, `mixture`).
15. Decomposition, manifolds and embeddings (`decomposition`, `manifold`, `embedding`).
16. Gaussian processes (`gp`).
17. Generalised additive models (`gam`).
18. Neural networks (`nn`, `networks`).
19. Anomaly detection (`anomaly`).
20. Time series (`timeseries`).
21. Survival (`survival`).
22. Text and sequences (`text`, sequence models in `pgm`).
23. Vision (`vision`).
24. Graphs (`graph`).
25. Recommenders (`recommenders`).

**Part 5. Probability and inference**
26. Distributions (`dists`).
27. Sampling and MCMC (`sampling`).
28. Probabilistic programs: VI, EP, NUTS, simulation-based inference (`probprog`).
29. Bayesian networks and message passing (`pgm`, `message-passing`).
30. Statistics and tests (`stats`, `covariance`).
31. Information theory (`information`).

**Part 6. Decisions and agents**
32. Search: mazes, A*, planning (`search`).
33. Environments and worlds: gridworlds, mazes, control tasks (`environments`, `worlds`).
34. Reinforcement learning: Q-learning to PPO (`rl`).
35. Bandits and agents (`agents`).
36. Games (`games`).
37. Dynamics and control (`dynamics`, `systems`, `stochastic`).

**Part 7. Reasoning and trust**
38. Logic: SAT and Prolog (`logic`).
39. Symbolic maths (`symbolic`).
40. Rules (`rules`).
41. Causal inference (`causal`).
42. Fairness (`fairness`).
43. Explaining models (`explain`).

**Part 8. Signals and fields**
44. Signal processing (`signal`).
45. Fields (`fields`).

Domains with no page of their own are covered inside another: `base`, `context`, `space`, `exposition`,
`estimator`, `problems`, `patterns`, `sketches`, `foundations`, `distances`, `numerics`, `scene`,
`graphics`.

## 5. Reference

The generated API docs, as now. Beside them, a render reference: the gallery recipes regrouped by render's own
structure (charts, panels, layouts, axes, interaction, animation, controls, scenes, maths, theme, export) in place of
the 27 sections. The recipes stay; they move and get one heading each.

## 6. Stages

1. The example contract: controls from option tables; an example runs live on the site under its still; render links.
2. Regroup the 34 examples by domain; fill the gaps (an example for each Guide page in parts 4 to 8, starting with
   svm, search/maze, rl, gp, gam, dists, logic, autodiff and the solvers page).
3. The site's Examples section and family index pages.
4. The Guide, parts 1 to 3 first (the ladder), then the tour.
5. The render reference (gallery regrouped).
6. The proof-of-concept app's smoke tests dropped; the site stops linking to it.

Checks (owner, 2026-12-20): lightweight. Each stage must compile (the type checks of the packages and apps it touches,
and the root type check, which covers `examples/`) and pass lint; no test runs.

## 7. Decisions

**D1. Example folders mirror the engine's domains** (`examples/svm/classification`). Recommended.
- For: an example sits where its model's code lives; the Guide tour maps one to one.
- Against: a reader looking for "classification" across families goes through the index, not the folders. A tag on
  each example (task: classification, regression, ...) gives that view without a second hierarchy.

**D2. The proof-of-concept app keeps only its type check.** Recommended.
- For: it can never hold up a merge, and it costs nothing to keep.
- Against: a page can break at run time unnoticed; it is a scratchpad, so that is acceptable.

**D3. Guide pages run their code live and show the code that ran.** Recommended.
- For: the code on screen is the code that runs; a reader can change a number and see it.
- Against: each page must stay fast in a browser; pages use small data (the library is for in-browser learning).

Owner's decisions (2026-12-20): agreed to the plan, to the Guide covering at least one thing for each principal engine
domain, and to treating the proof-of-concept app as disposable. D1 to D3 as recommended unless the owner says otherwise.
