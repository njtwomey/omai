# Periodic engine review, December 2026: areas 1 and 3

Branch main at 2cfa5b3ac, local only. Read and probe only; nothing in the repository was changed.
Probes and their outputs are in /private/tmp/claude-501/s/270216840478/scratchpad/review/probes/, scan outputs in
/private/tmp/claude-501/s/270216840478/scratchpad/review/scans/. Paths below are relative to packages/engine/src/lib.

Counts: 17 findings. By severity: 7 bug, 8 risk, 2 nit. By primary category: repeatability 5, observability 3,
correctness 3, rule 3, design 3.

Ranked, most severe first.

## F1. A fork with a new seed does not change a trainer session's trajectory

- Area 1. learn/bases/_define-trainer.ts:206; nn/training/fit.ts:602, 719, 823; trace/session.ts:400, 629-646.
- Category: repeatability. Severity: bug. CONFIRMED.
- Scenario: mlpClassifier({ hidden: [8], solver: 'gradient', epochs: 4, batchSize: 8 }).session(moons, { key: key(0) }),
  advance 10 steps, then fork(5) and fork(5, { seed: 999 }). The second fork's run id says seed 999, but its training
  losses are identical to the first fork's (0.640152, 0.507056, 0.775979, ...).
- Cause: the session gives make() the key built = foldIn(root, 7). A fork with a new seed changes root but keeps built
  (session.ts:646). The trainer bakes fitAlgorithm's key from built (foldIn(key, 1), _define-trainer.ts:206), and
  fitAlgorithm draws every shuffle and dropout key from that options.key (fit.ts:602 base, 603 shuffleKey, 719
  foldIn(foldIn(base, 3), step)). ctx.key, the only thing a fork reseeds, is read only for an L-BFGS phase's init
  (fit.ts:823).
- Reach: every session on the trainer base. The sweep (probes/fork-seed.out.txt) lists 35 of them as FORK-SEED-IGNORED,
  among them mlp*, autoencoder, variationalAutoencoder, simclr, byol, kan*, bayesByBackprop*, gcn and graph models,
  imageClassifier, sequenceModelTrainer, deepSvdd and autoencoderDetector.
- Evidence: probes/fork-seed-confirm.mjs (both forks print the same ten losses, run ids mlp-classifier:0@5 and
  mlp-classifier:999@5); probes/fork-seed.mjs and probes/fork-seed.out.txt.
- Fix: in fitAlgorithm, derive the minibatch order and dropout keys of a step from ctx.key (foldIn(ctx.key, ...)), and
  keep options.key for the initial parameters only. The trainer base then needs no change.

## F2. Algorithms that close over a key at construction ignore the run's key, so neither the seed nor a fork seed reaches them

- Area 1. dynamics/filtering/particle.ts:310 and :618 (root = options.key ?? makeKey(0), steps use foldIn(root, t + 1));
  dynamics/filtering/nonlinear.ts:684; learn/feature-selection-wrappers.ts:1120 (stabilitySelection subsamples from
  foldIn(key, 1 + s.done)).
- Category: repeatability. Severity: bug. CONFIRMED (particle filter), PLAUSIBLE (the other two, by reading).
- Scenario: runAlgorithm(bootstrapParticleAlgorithm(model, obs, { particles: 20 }), { key: key(0) }) and the same with
  key(5) both give logEvidence -1.318920604704954. A user who passes a key to the run, or forks a timeseries
  particleFilter session with a new seed, gets the same resampling every time. Without options.key it silently uses key(0).
- Evidence: probes/fork-seed-confirm.mjs (first line); probes/fork-seed.out.txt (timeseries/particleFilter,
  learn/stabilitySelection).
- Fix: draw per-step randomness from ctx.key (as diffusionTrainer and the MCMC methods do), and keep a construction-time
  key only for what init draws. The fork-seed sweep lists about 90 sessions where a new fork seed changes nothing. Many of
  them only draw at init (k-means seeding, GMM init, S-estimator starts), where that is correct. They need sorting with
  the rule above.

## F3. Sessions without serialise cannot seek, fork or probe a past step under the default past: true

- Area 1. trace/session.ts:595 (stateAt calls seek on the tape whenever past is on); trace/checkpoint.ts:113.
- Category: repeatability / observability. Severity: bug. CONFIRMED.
- Scenario: miniBatchKMeans session, advance() to the end, stateAt(5) throws "seek: no checkpoint at or before step 5".
  The tape holds no checkpoints because the algorithm has no serialise. With past: false the same session would replay
  from init and succeed. fork(t) and probe(t) for t below the current step fail the same way.
- Reach (from the sweep): cluster/miniBatchKMeans, learn/puClassifier, labelProportionClassifier, entropyMinimisation,
  meanMapClassifier, metricEncoder, fewShotNetwork, dualEncoder, semiSupervisedClassifier, federatedClassifier,
  continualClassifier, linear/ransacRegressor, mixture/dirichletProcessMixture, nn/truncatedBpttAlgorithm.
- Evidence: probes/sweep-repeat.out.txt (ERR lines); probes/fork-detail.mjs ("seek ERR ... serialise? undefined").
- Fix: in stateAt, when raw.serialise is undefined, replay from init (or from the fork's origin) as the no-past branch
  already does. Add serialise to these algorithms. Make a missing serialise a conformance failure for sessions.

## F4. queries() writes a family channel as one summarised tensor that cannot be read back

- Area 1. learn/bases/_observed.ts:138-141 (ctx.log(channel, logged(type, value)) for every channel).
- Category: observability. Severity: bug. CONFIRMED.
- Scenario: a predict table with 'q/named/_' = map of tensors, queried with 'all'. The tape gets one tensor event named
  'q/named/_', and readChannel(run, table, 'q/named/*') throws "the tape holds a summary, not the values". query.observed
  holds the raw value, so the observed record and the run disagree. The fit path uses channelWriter, which writes a
  family as one path per name and wraps message channels in asMessage. queries() bypasses both, so a message-kind predict
  channel holding a number would also be read as a metric.
- Evidence: probes/queries-named-tensors.mjs.
- Fix: write through channelWriter(ctx, table) in queries(), the same writer fitTape uses.

## F5. betainc is wrong when a and b are both large, near the bulk

- Area 3 (known issue, refined). numerics/special (betainc).
- Category: correctness. Severity: bug. CONFIRMED against scipy.special.betainc.
- Scenario: betainc(a, a, 0.5) is 0.5 by symmetry. omai gives 0.50013 at a = 1e14, 0.5558 at 1e15, 0.7902 at 1e16 and
  0.9298 at 1e17. a = 3b at x = 0.25 drifts in the same way (0.4367 against 0.5000 at 1e15). Large b with small a is fine
  (a = 0.5, b up to 1e20 agrees to 1e-14). The known "b above about 1e16" is really "a and b both above about 1e13".
  The error is 1e-10 at 1e12 and 2.6e-4 at 1e14.
- Evidence: probes/betainc-grid.mjs, probes/betainc_grid.py, probes/betainc-grid2.out.txt.
- Fix: for large a and b use the uniform asymptotic expansion (Temme; DiDonato and Morris BASYM, as in Boost ibeta and
  scipy's cephes incbet), switching on min(a, b) over some threshold.

## F6. Losses broadcast mismatched shapes into a wrong number

- Area 3 (known issue, confirmed). losses/generative.ts:371 (bernoulliLogLikelihood), losses/preference.ts:66
  (bradleyTerry), :110 (dpo), and the others on the known list.
- Category: correctness. Severity: bug. CONFIRMED.
- Scenario: bernoulliLogLikelihood(logits [3,1], x [3]), the common decoder-output-with-a-trailing-1 mistake, returns
  [-1.92, -2.94, -2.38] where [-0.47, -0.31, -0.13] is meant: it sums over a broadcast [3,3]. dpo with policyChosen [2]
  and policyRejected [2,1] averages 4 cross pairs. multiLabelSoftMargin throws only when the shapes do not broadcast.
- Evidence: probes/loss-shapes.mjs.
- Fix: one shared sameShape(name, a, b) check at the entry of every pairwise loss (most of losses/ already has one).

## F7. A fit given an explicit key still depends on the global seed (timeContrastiveLearning)

- Area 1. decomposition/nonlinear-ica.ts:454 (fastIca.fit({ x: ... }) with no key, so resolveKey falls back to the
  default context).
- Category: repeatability. Severity: bug. CONFIRMED.
- Scenario: timeContrastiveLearning session with key(0): its tape changes when setDefaultContext(createContext({ seed: 5 }))
  is called before the run (first difference at model/params, step 0).
- Evidence: probes/explicit-key-vs-global-seed.mjs; probes/default-context-spy.out.txt.
- Fix: pass foldIn(key, n) to the inner fastIca.fit. The spy also shows inner fits by name that ignore the outer key, with
  no effect on the result today: soft trees to their oblique start, crossConformal and crossValPredict, t-SNE, PaCMAP and
  TriMAP to their PCA init, and the conditional VAE to nearest-centroid. Each should forward a derived key, so that the
  seed reaches them if they ever draw.

## F8. Library code reads the process-wide module counter, against default.ts's own contract

- Area 1. nn/module/module.ts:65-82 (initKey numbers keyless modules per default context); context/default.ts:9-10 says
  "Core functions never read it".
- Category: repeatability / design. Severity: risk. CONFIRMED.
- Scenario: (a) stochastic.scoreNetwork({ dim: 1, hidden: [4] }) called twice gives different weights, so
  diffusionTrainer on a fresh network differs from run to run in one process. Same seed, different numbers: 10
  conformance cases show it (REPEAT-DIFF: fields/fitNerf*, learn/domainAdaptation, dpSgd, gradientLeakage,
  stochastic/diffusion, flowMatching, consistency, progressiveDistillation, trainFlowMatching, distilProgressive). (b)
  Fitting metricEncoder, fewShotNetwork, dualEncoder, semiSupervisedClassifier, gcnClassifier, graph autoencoders,
  federatedClassifier, continualClassifier or contrastiveDualEncoder with an explicit key builds modules without one.
  This advances the global counter (8 to 58 draws per fit). Their own results are unaffected (the weights are re-made from
  the key), but every keyless module the user builds afterwards gets different weights.
- Evidence: probes/diffusion-repeat.mjs (net params equal: false); probes/default-context-spy.out.txt;
  probes/sweep-repeat.out.txt.
- Fix: inside lib/, pass a key to every module constructor (a lint rule can find keyless new Linear/mlp in lib/). Make
  the key required on library helpers such as scoreNetwork and nerfModel, or derive it from their caller's key. Give the
  conformance case tables keys.

## F9. Run ids and session.seed say seed 0 for runs that were not drawn from key(0)

- Area 1. trace/session.ts:416-419, 465.
- Category: observability. Severity: risk. CONFIRMED.
- Scenario: mlpClassifier sessions with no key under default contexts of seed 0 and seed 5, and one with key(0), all
  get runId 'mlp-classifier:0' and session.seed 0. Their first losses are 0.7166, 0.7347 and 0.6085. Only the run
  event's key words tell them apart. A tape that holds several such runs, or a comparison keyed by run id, mixes them.
- Evidence: probes/runid-collision.mjs.
- Fix: when the root key is not key(n), make the run id from the key words (name:k<hex>) and leave session.seed
  undefined, as the run event already does (seed: null).

## F10. Fixed-length HMC gives biased draws for some step counts on a Gaussian

- Area 3 (known issue, refined). probprog/inference/mcmc-methods.ts:273-300 (numSteps default 10, no jitter).
- Category: correctness. Severity: risk. CONFIRMED.
- Scenario: mu ~ N(0,1), y = 1 ~ N(mu, 1) (posterior N(0.5, 0.707)), 1 chain, 500 warmup, 2000 draws. numSteps 10 gives
  mean 0.503, sd 0.69 (seed 0) and 0.497, 0.73 (seed 1). numSteps 7 gives mean 0.225, sd 0.72. NUTS gives 0.497 and
  0.707. The known sd of 1.24 did not reproduce at this configuration: the failure depends on (L, tuned step size), the
  periodicity of a fixed trajectory on a Gaussian.
- Evidence: probes/hmc-resonance.mjs.
- Fix: jitter the step size or the number of steps per transition (Neal 2011, section 5.4.2; Stan's stepsize_jitter;
  NumPyro's random path length). This removes the resonance whatever the default.

## F11. Estimators fused to one solver on a smooth objective

- Area 3. learn/weak-supervision.ts:1654 (puClassifier), :2088 (labelProportionClassifier), :2307 (meanMapClassifier):
  lbfgsAlgorithm called directly; learn/calibration.ts:196 logisticNewton, a private Newton loop (not an Algorithm, so
  untraced) behind plattScaling and betaCalibration; learn/recommender-factors.ts svdppRecommender (SGD only).
- Category: rule. Severity: risk. PLAUSIBLE (reading).
- Scenario: these models cannot be fitted with another solver, and calibration's Newton steps never reach a tape.
- Fix: expose each objective as a SmoothProblem and take solver from smoothSolvers (optim/solvers.ts), as the GLMs do.

## F12. Duplicated implementations and local copies of shared helpers

- Area 3. Category: rule. Severity: risk. CONFIRMED (scan and reading).
- Known, confirmed: rl/gittins.ts and agents/gittins.ts both export gittinsAlgorithm and gittinsIndex (with
  agents/bandits.ts gittinsBernoulli beside them); vision/rand-augment.ts and vision/random-augment.ts (recolour more than
  60% alike); learn/dual-encoder.ts and learn/contrastive-dual-encoder.ts; learn/physics-informed-network.ts and
  learn/physics-informed.ts.
- New: trees/hoeffding.ts:112 a local normalCdf (Abramowitz and Stegun 26.2.17, error up to 7.5e-8) instead of
  numerics/special ndtr; text/subword/unigram.ts:330 a local digamma; local logsumexp in pgm/learning/gmm-hmm.ts and
  probprog/inference/ep-multistart.ts; the identical normCdf wrapper in four files (learn/model-selection/compare.ts:25,
  causal/_dense.ts:14, stats/_util.ts:101, survival/_util.ts:8); dists/conjugacy.ts:68 transposeLast, 192 tokens against
  dists/multivariate/matrix.ts:51. Also 17 identical function bodies across files (scans/names-strict.txt), e.g.
  networkOf in three learn networks and statsOf and emptyChain in _mcmc-driver.ts and nuts-method.ts.
  agents/_multi-agent.ts:131 reservoirSample has the name of sketches/reservoir.ts's but a different meaning (uniform with
  replacement from a buffer).
- Fix: one home each (numerics/special, tensor ops, one Gittins module, one augmentation module); rename the agents
  sampler.

## F13. Domains reach into other domains' private files

- Area 3. Category: design. Severity: risk. CONFIRMED (grep).
- 39 imports in 17 domain pairs. The largest: explain -> learn/_shared.ts (10), fairness -> metrics/_labels.ts (5),
  svm -> optim/_smo-core.ts and _smo-problems.ts (6), mixture -> learn/_classify.ts (3), message-passing ->
  numerics/special/_kernels.ts (4), agents -> rl/_tables.ts, tune -> learn/model-selection/_candidate.ts.
- Fix: promote what is shared to a public module of its domain, or move it to the domain that uses it.

## F14. The conformance suite has no repeatability rule

- Area 1. trace/observables.ts:73 (rules R0-R10 cover running, declared against emitted, metadata, stop tests, end
  status, unwatched cost, dear paths, budgets, completeness).
- Category: design. Severity: risk. CONFIRMED (reading; F1-F3 and F8 went through it).
- Fix: add a rule that runs each case twice with the same seed and compares tapes, compares stateAt(k) with a session
  advanced to k, and compares fork(k) with the straight run (probes/sweep-repeat.mjs is a working draft). Add a softer
  check that a fork seed changes something for cases that declare per-step randomness.

## F15. The rule against hand-built arrays is far from the code

- Area 3. Category: rule. Severity: risk. CONFIRMED (grep).
- About 8,600 lines of published lib/ use new Float64Array(, Array.from({ length or .fill(0). The most are in learn
  (631), optim (526), signal (487), numerics (471), dynamics (437) and pgm (434). Example: particle.ts builds new
  Float64Array(N).fill(-Math.log(N)) for weights.
- Fix: an owner decision on scope. Either a lint ratchet per domain (count may not grow), or narrow the rule to public
  signatures and page code, which is what scripts/banned.ts enforces today.

## F16. Per-step training-set scoring is a cost, not a correctness issue, but it is not marked dear

- Area 1. learn/bases/kinds.ts:61-104.
- Category: observability. Severity: nit. CONFIRMED.
- Scenario: a kMeans session logs model/assignments on every step only when subscribed (logs: 'all'). Default and
  fit-channel sessions do not compute it (probes/session-rescoring.mjs). The derived paths model/predictions,
  model/assignments and model/scores predict every training row each step, but only decision-surface and embedding are
  marked cost: 'dear', so R6's guard does not cover them.
- Fix: mark them dear, so a one-path subscription never computes them.

## F17. Smaller points

- Category: design. Severity: nit. CONFIRMED (scan).
- scan.mjs reports layering against the documented order: context -> trace and context -> random,
  losses -> dists, optim -> dists and optim -> exposition, autodiff -> scene. Also metrics -> signal and text,
  stats -> information, kernels -> graph, losses -> information (core importing constructed domains).
- random/key.ts keyFromPath hashes names to 32 bits (FNV-1a), so a name and its numeric hash give the same key (name
  collisions are possible in principle). This does not matter in practice; worth a sentence in the TSDoc.
- Severity: nit, CONFIRMED: the rfecv, bart, node2vec, cn2 and prism differences in the first sweep came from my probe
  (inner-run step numbers mixed in, and a cycle guard that flagged shared references). They are not findings; recorded
  here so nobody chases them.

## Known issues not re-probed in this pass

HDBSCAN's three differences from scikit-learn, svi-cubo collapsing on the normal-mean model, and gamlssAlgorithm in rs
mode with no predictors reporting converged. They stay as recorded in docs/history/progress-2026-12-17.md.

## Looked at, nothing found

- Same-seed tapes for every case in the 59 observables-*-cases.ts tables: all identical except the 10 keyless-module
  cases in F8 (probes/sweep-repeat.out.txt).
- seek(k) against a fresh session advanced to k, for every session case with serialise: all agree (the only
  differences were F8's keyless cases and my probe's artefacts).
- fork(k) with the same seed against the straight run: identical event sets for every session case (probes/fork-seed.out.txt,
  forkSameEqualsStraight true except F8 cases and inner-run numbering artefacts).
- Forks with a new seed for the samplers and variational methods (rwm, mala, hmc, nuts, slice, SVI family, SMC, nested,
  bridge): all branch correctly. So do the forests, bagging, isolation forests, umap, svgp and sgd.
- trace/_keys.ts key tags (init 0, steps 1, make 7) and their use in session.ts: no key reuse between init, steps and make.
- random/key.ts (key, split, foldIn with domain tags), context/ (createContext, derive, resolveKey, the default
  context on globalThis): pure, no hidden state besides the documented default.
- Clocks, Math.random and console in published source: none (only comments mention performance.now).
- learn/bases/_iterative.ts key handling and caching by (hyper, key); _define-trainer.ts caches by JSON of the hyper,
  which is safe because function-valued settings are fixed per estimator instance.
- Declared against emitted channels: rule R1 already checks this, and only one R1 exemption exists (learn).
- exposition/: read the index and _check.ts only; no probe.

## Added after stage 2 (2026-12-18)

### F18. Laplace's gradient tolerance is tighter than its line search can meet (risk, correctness of status)

`laplaceMethod` runs L-BFGS with `gradTol` 1e-10 relative to the starting gradient (`probprog/variational/methods/laplace-method.ts:99, 244`).
After D1 moved the initial-parameter search, Laplace on the non-centred eight schools at seed 0 reaches the same mode as before
(mean error equal to eight digits) but its line search stalls at a gradient of 3.8e-8, and the run ends `completed` instead of
`converged` (`stallStop` in `optim/minimize/_shared.ts`). Which status a run reports then depends on the start, not on the fit.
Fix to consider: a tolerance a line search can meet in double precision (scipy's default `gtol` is 1e-5), or a stall rule that
calls a stall at the precision limit converged.
