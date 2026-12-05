# Dynamics, reinforcement learning, logic, causal inference, survival, anomaly detection and data: efficiency review

Read-only review for speed of `packages/engine/src/lib/` `dynamics` (ODE and SDE, filtering, control, PDE, mechanics, systems, maps,
fractals, automata), `rl`, `agents`, `environments`, `games`, `logic`, `causal`, `survival`, `anomaly`, `data`, `symbolic`,
`information`, `metrics` and `exposition`, at commit f58d0ccfe. It builds on `docs/perf/core-efficiency-audit.md`, the three
`core-*-efficiency.md` reviews, `kernels-data-exposition-scene.md` and `dists-stats-metrics.md`, and leaves out what they hold.
Paths are relative to `packages/engine/src/lib/` unless they start with `docs/` or `packages/`. No source file was changed, and no
test suite, tsc, gate, fixture check or dev server was run.

## How it was measured

Node with `--experimental-transform-types`, the engine source run directly. About 130 workloads were run, a script per area (a few dozen processes), at sizes a caller would use (a few hundred to a few thousand elements; 100 to 4000 rows; list programs of 100 to 3200 items).
Every workload ran after a warm-up of 300 ms and then repeated for 0.3 to 0.5 s. **The machine was shared with other agents (load
average about 26), so wall-clock times scattered by a factor of 2 to 4.** The harness therefore reads CPU time
(`process.cpuUsage`) and reports the minimum and the median of the repeats; where the two differ a lot, both are quoted, and the
ratios between two runs made back to back are the figures to trust. Where the cost of a size matters, the workload was run at three
sizes (a "scale" run, quoted as total time and time per unit) so that a quadratic path shows as a per-unit cost that grows.
Profiles are `node --cpu-prof` with a self-time aggregator; the shares quoted are shares of the whole profile, which includes 1 to
5 s of module loading and transpiling in every process, so they understate the share of the run itself.

Four fixes were prototyped outside the repository, to prove the gain and, where noted, that the result is identical to the last
bit: the unresolved event in `logic/resolution.ts` (a patched copy of `lib/`), the histogram form of `correlationDimension`, the
Fenwick-tree concordance index and the packed sparse LU solve. The scripts and the copy are in the scratchpad
(`/private/tmp/claude-501/s/270216840478/scratchpad/`: `h.ts` the harness, `proto/lib` the patched copy, `nl2.ts` and `nl3.ts` the
histogram, `cc2.ts` the concordance, `slu1.ts` and `slu2.ts` the sparse LU, `lg5.ts` to `lg7.ts` the logic probes, `ode1.ts` to
`ode3.ts` the ODE runs, `ag1.ts` and `ag2.ts` the agents). A reboot clears the scratchpad.

## 1. Summary

**State of the area.** Most of it is already fast, and fast in the way the earlier audit asked for: the ODE solvers run on typed
arrays (`ode/_vec.ts`), the environments step in 3 to 16 us, the RL training loops add 0.5 to 6 us per step, CFR costs 0.35 us per
tree node, the SAT solvers, the entropy coders, the Kaplan-Meier, log-rank, IPW, AIPW and matching estimators, isolation forest and
LOF, the data splits and batchers (1e5 rows in 10 to 26 ms) and nearly every metric are linear and quick (section 6). The trouble
is in a handful of places where one path is quadratic or copies a growing or large value on every step, and in the fields and
matrices built from tensor operations on tiny arrays. Each of those turns a millisecond job into seconds at sizes that are still
small, and most have a fix of a day or less (section 2).

**What matters most**, in the order of the ranking in section 2:
1. **Prolog resolves every goal in full for an event log that is usually not read** (DR-1, DR-2). A query over a list of 1600
   items takes 889 ms; with the event left unresolved it takes 8.3 ms (107 times; 182 times at 3200 items, where it is 3.9 s
   against 21 ms). A program of ordinary size (naive reverse of 40 items) gains 4 to 6 times. A separate defect: `applySubstitution`
   recurses along list spines and throws a stack overflow at about 5000 items.
2. **Two exact algorithms are quadratic where the standard one is not** (DR-3, DR-4, DR-13): `correlationDimension` sorts all
   n(n-1)/2 distances with a comparator (830 ms at 1600 points; 20 ms with a histogram of the radii, same bits), and the survival
   concordance index compares all pairs inside every Cox and AFT fit (212 ms of a 476 ms Cox fit at 8000 rows, 46% of the
   profile; a Fenwick tree does it in 2.7 ms with identical counts).
3. **Immutable state that copies what it holds on every step** (DR-5, DR-7, DR-11). The chaos game copies its whole cloud each
   step: 1.2 ms a step (100 points) once the cloud has filled, a 32,000-step run takes 37 s. The tabular agents copy the Q table
   twice per update (12 of the 28 us of a Taxi step; 125 us at 30,000 entries; Dyna-Q 700 us a step). The PDE, game-learning,
   changepoint and particle-filter states spread their growing histories (3.8 times at 16,000 steps for the heat equation, 18 times
   per step at 32,000 rounds of fictitious play).
4. **Dense or Map-based structures where the problem is sparse** (DR-6, DR-8). The sparse direct solver keeps rows as Maps: each
   implicit time step of a 2-D PDE on a 41 by 41 grid spends 1 ms in a solve that takes 0.14 ms over typed arrays (bit-identical),
   and the factorisation takes 0.13 to 0.33 s at 1681 unknowns, 1.0 s at 3721 and 3.9 s at 6561, where a banded factor takes a few
   milliseconds. The dense transition array of `TabularMdp` makes policy iteration on Taxi 25 times slower than value iteration
   (1.16 s against 46 ms) and caps the problem size at a few thousand states.
5. **Fields, forces and small matrices built from tensor operations** (DR-9, DR-10). A Lorenz field costs 18.6 us a call and the
   same field over the typed array about 0.5 us; a whole RK45 solve takes 125 to 160 ms against 3 to 20 ms. The n-body force is
   10 to 25 times a direct loop, and the iLQR backward pass spends 70 us a time step on 2 by 2 matrices.

**What is already good.** Section 6 lists it; in short, everything not named in section 2 scales as it should, apart from the
per-step cost of sessions observing every step (core AT-3, not repeated here).

## 2. Findings, ranked

Ranked by the gain on a realistic call times the ease of the fix. "Risk" says whether a result could change, even in the last bit.
"Effort" is small (under a day), medium (a few days) or large. Gains are measured unless marked "estimate". "Decision" refers to
section 4.

| ID    | Where                                                                                                        | What                                                       | Measured cost                                                                | Gain                                    | Effort          | Result changes                   | Decision |
| ----- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------- | --------------- | -------------------------------- | -------- |
| DR-1  | `logic/resolution.ts:404`                                                                                    | every event resolves its goal in full                      | 889 ms at 1600 list items                                                    | 107x to 182x (list), 4-6x               | small           | event text of huge goals         | O1       |
| DR-2  | `logic/unify.ts:86`                                                                                          | `applySubstitution` recurses along a list                  | stack overflow at about 5000 items                                           | removes a crash                         | small           | none                             | none     |
| DR-3  | `dynamics/nonlinear.ts:350`                                                                                  | `correlationDimension` sorts n^2/2 distances by comparator | 830 ms at 1600 points                                                        | 40x, memory n^2/2 to k                  | small           | none (checked)                   | none     |
| DR-4  | `survival/concordance.ts:52`                                                                                 | concordance index is O(n^2) inside every Cox and AFT fit   | 212 ms of 476 ms at n = 8000                                                 | 95x there, fits 1.8x                    | small           | none (checked)                   | none     |
| DR-5  | `dynamics/fractals/ifs.ts:231`                                                                               | chaos game copies the whole cloud every step               | 1.2 ms a step, 37 s for 32,000 steps                                         | 100x to 200x (estimate)                 | small           | none                             | none     |
| DR-6  | `dynamics/ode/_sparse-lu.ts:15,76`                                                                           | Map-based sparse LU: slow solve, no banded factor          | solve 1 ms, factor 0.13 to 3.9 s                                             | solve 6-7x; factor 40x+ (est.)          | small to medium | none (solve), last bits (banded) | O8       |
| DR-7  | `agents/_tabular.ts:147`, `agents/tabular.ts:87`                                                             | tabular agents copy Q and visits per update                | 12 of 28 us a step (Taxi); Dyna-Q 700 us                                     | 2x, 10x at 30k, Dyna-Q 5-10x            | medium          | none                             | O3       |
| DR-8  | `rl/mdp.ts:72,117,505`                                                                                       | dense `nS*nA*nS` transition array; dense exact evaluation  | policy iteration 1.16 s vs value iteration 46 ms (Taxi)                      | 20-60x (est.)                           | large           | last bits (exact solve)          | O4       |
| DR-9  | `dynamics/named-systems.ts:14` and others                                                                    | fields and forces built from tensor ops on tiny arrays     | 18.6 us a Lorenz call; RK45 125-160 ms                                       | 8x to 40x per solve                     | medium          | none expected                    | O5       |
| DR-10 | `dynamics/control/trajectory.ts:140,214`                                                                     | iLQR backward pass and line search in tensor ops           | 4.7 ms an iteration at horizon 60                                            | 3x to 4x (estimate)                     | medium          | last bits                        | O6       |
| DR-11 | `dynamics/pde/*.ts`, `games/learning.ts:117`, `dynamics/filtering/changepoint.ts:261,443`, `particle.ts:346` | growing histories spread each step                         | heat 1-D 16,000 steps 1.1 s vs 0.3 s; fictitious play 18x per step at 32,000 | 3.8x to 18x at the long end             | medium          | none                             | O2       |
| DR-12 | `logic/_relations.ts:8,128`                                                                                  | Datalog: string fact keys, join scans a whole predicate    | transitive closure n = 80: 124 ms                                            | 2x now, 10x+ at n = 400 (estimate)      | medium          | none (keep order)                | none     |
| DR-13 | `information/stream-coding.ts:56,89`                                                                         | adaptive coder rebuilds cumulative counts per symbol       | 1.9 us a symbol at K = 256                                                   | 9x at K = 256 (estimate)                | small           | none                             | none     |
| DR-14 | `dynamics/filtering/changepoint.ts`                                                                          | exact BOCPD is O(T) a step                                 | 12 to 35 us a step from T = 200 to 3200                                      | needs truncation                        | small           | yes (approximation)              | O7       |
| DR-15 | `metrics/cluster-validity.ts:74,242`                                                                         | silhouette and Dunn build the whole n by n distance matrix | 254 ms and 128 MB at n = 4000                                                | memory n^2 to n*k; 2x                   | small           | none expected                    | none     |
| DR-16 | `dynamics/nonlinear.ts:454`                                                                                  | default lag of `largestLyapunovExponent` by direct DFT     | 18 ms at n = 800, quadratic                                                  | 3x at 800, hundreds of x at 10^4 (est.) | small           | none expected                    | none     |
| DR-17 | `dynamics/flocking.ts:140` and small items                                                                   | boids scan all pairs; `kuramotoField` on a network; others | 119 ms a step at 2400 boids                                                  | 10x to 20x at 2400 (estimate)           | medium          | last bits                        | none     |

### DR-1. Prolog resolves every goal in full for the event log

- **Where:** `logic/resolution.ts:404-406` (`emit`: `s.b.resolve(e.goal)` for every event that carries a goal: call, redo, fail, exit, depth and exception),
  which reaches `applySubstitution` (`logic/unify.ts:84`) through `Bindings.resolve` (`unify.ts:272`).
- **Evidence:** a query over a long list is quadratic. `range(1, N, L), len(L, K)` takes 3.4 ms at N = 100, 51 ms at 400, 889 ms
  at 1600 and 3855 ms at 3200 (34, 127, 556 and 1205 us per item). The profile at N = 3200 has `go` (the recursive walk in
  `applySubstitution`) at 45% self time and `Bindings.get` at 17%. Every call event instantiates its goal, and a goal that carries
  the list (`len(L, K)` with `L` bound to the whole list) walks all N cells; N events times N cells. With `emit` pushing the event
  unresolved (a patched copy outside the repository: the ceiling of the fix, not the fix) the same four runs take 0.5, 1.7, 8.3
  and 21.2 ms, 4.3 to 6.6 us per item and flat. Naive reverse of 40 items (861 inferences): 7.6 ms to 1.2 ms (minimum; medians
  9.4 and 2.3). `fib(17)`: 31.9 to 25.9 ms (minimum; medians 44 and 29).
- **Who pays:** every Prolog run, whether or not anyone reads the events. `step` clears `s.events` (line 844) and `observe`
  (lines 909-910) is the only reader. The cost grows with the size of the terms in play, so list-processing programs (the usual
  Prolog teaching programs) pay the most, and the page that animates a long list stalls first.
- **Fix:** do not instantiate the goal in `emit` without a bound. Three ways, in order of preference. (a) Resolve with a node
  budget (`resolveBounded(t, 200)`: the goal as instantiated, with a marker where it is cut): cost per event is O(200), the event
  text of every ordinary goal is unchanged, and only goals larger than the budget show an ellipsis. (b) A machine option that turns
  events off (`events: false`), for callers who read only solutions. (c) Keep the goal and a snapshot of the trail position and
  resolve at read time; this is wrong after backtracking (the bindings are undone) and is not recommended. `resolvent` (line 407)
  resolves the pending goals for the tree record and should get the same budget.
- **Expected gain:** 107 times at N = 1600 and 182 times at N = 3200 on the list program; 4 to 6 times on naive reverse; 1.2 to
  1.5 times on `fib`. With a budget the figures sit a little below the prototype's.
- **Risk:** solutions, bindings and the tree are unchanged; the text of events for goals above the budget changes (display only).
  Pins that show an event of a large goal, if any, change.
- **Effort:** small (one function and its callers, one test with a list of 5000 items).

### DR-2. `applySubstitution` overflows the stack on a list of about 5000 items

- **Where:** `logic/unify.ts:86` (the recursive `go`).
- **Evidence:** a probe on a list of N numbers ending in a variable: `termToString`, `termVariables`, `unify` of two lists and
  `listItems` all succeed at N = 40,000, while `applySubstitution` throws `RangeError: Maximum call stack size exceeded` at N = 5000
  (it passes at 2000). In Prolog, `range(1, 6400, L), len(L, K)` died with the same error before the benchmark was capped.
- **Who pays:** any query whose answer binds a variable to a list longer than about 3000 to 5000 items, and every `resolve` of such
  a term (DR-1 multiplies the exposure).
- **Fix:** iterate along the last argument of a compound (the list spine) in `go` and keep the recursion for the other arguments;
  keep the active set for cycles. The other term walkers already do this (`unifyInto` is iterative).
- **Expected gain:** removes the crash; a few percent of speed on long lists.
- **Risk:** none (the same terms, with the same sharing of unchanged subterms).
- **Effort:** small.

### DR-3. `correlationDimension` sorts n(n-1)/2 distances with a comparator

- **Where:** `dynamics/nonlinear.ts:333-351` (`dists.push` of every pair, then `dists.sort((a, b) => a - b)`, then a binary search per
  radius).
- **Evidence:** 23 ms at 400 points, 138 ms at 800 and 858 ms at 1600 (minima; quadratic and then some, from the comparator sort of a plain
  `number[]` of 1.28 million doubles). A histogram of the radii (for each pair, a binary search among the 55 default radii and a
  counter increment; then a running sum) takes 19.4 ms at 1600 points, 40 times less, and gives the same `logR` and `logC` bit for
  bit (checked at 800 points). A typed-array sort of the same 1.28 million values alone takes 130 ms. The pair array also costs
  memory: n(n-1)/2 doubles is 100 MB at 5000 points, and the sort is minutes there.
- **Who pays:** every caller with a series of more than about a thousand points, which is the size a dimension estimate needs to be
  worth reading (the cost is already 0.8 s at 1600).
- **Fix:** the histogram. It needs the radii sorted: sort a copy and keep the output order of `options.radii` (the default radii are
  already ascending).
- **Expected gain:** 40 times at 1600 points; memory from n^2/2 to the number of radii.
- **Risk:** none (integer counts; checked for the default radii).
- **Effort:** small.

### DR-4. The concordance index is O(n^2) and runs inside every Cox and AFT fit

- **Where:** `survival/concordance.ts:52-82` (the double loop over all pairs); called at `survival/cox.ts:474` and `survival/aft.ts:352`.
- **Evidence:** `concordanceIndex` alone: 0.46 ms at 500 rows, 10.7 ms at 2000, 211 ms at 8000 (quadratic). `coxPh` at 8000 rows takes
  396 ms (minimum; median 476) and `aft` 371 ms (median 452); the concordance is 211 of those milliseconds in the Cox fit and
  46% of the whole profile of a Cox run. At 2000 rows it is 11 of 37 ms. A Fenwick tree over the dense ranks of the scores (sort by
  time descending; for each group of equal times insert its censored members, query its events, then insert its events) takes
  0.56 ms at 2000, 2.5 ms at 8000 and 11.5 ms at 32,000, and gives identical concordant, discordant and tied counts on data with
  many ties in both time and score (checked at 2000, 8000 and 32,000). The library would take about 3.4 s at 32,000 (quadratic extrapolation).
- **Who pays:** every Cox and AFT fit (the concordance is computed eagerly as a summary field) and every direct call.
- **Fix:** the Fenwick form above. The counts are integers, so the result is the same number.
- **Expected gain:** 22 times at 2000, 95 times at 8000 for the index; Cox and AFT fits 1.4 times at 2000 rows and 1.8 times at 8000.
- **Risk:** none.
- **Effort:** small.

### DR-5. The chaos game copies its whole cloud on every step

- **Where:** `dynamics/fractals/ifs.ts:229-232` (`new Float64Array(s.cloud.length + 2 * room); cloud.set(s.cloud)`).
- **Evidence:** per step (100 points): 597 us at 2000 steps, 1008 us at 8000 and 1156 us at 32,000, i.e. 1.2 s, 8.1 s and 37 s in
  all. A step's own work is 100 affine maps (about 5 us, estimate). The cloud is capped at `keep` = 200,000 points (3.2 MB); once it is full
  `room` is 0 and the step still allocates and copies 3.2 MB to return an identical array. The profile has `step` at 60% self
  time (the copy), the draws at 1.6%.
- **Who pays:** every page and example that runs the chaos game: the first second of a run is spent copying, and a long run is
  dominated by it.
- **Fix:** two steps. (a) When `room` is 0 return `s.cloud` itself (no copy: the state is immutable and the array is never written
  after the step that filled it). (b) Before the cap, append into chunks (a list of per-step arrays, or the two-level persistent
  chunks of `rl/buffers.ts`: one chunk copied per add) and concatenate once in `observe`; `observe` already returns the cloud as one
  tensor, so it concatenates on demand only when observed.
- **Expected gain:** 100 to 200 times per step once the cloud is full; a 2000-step run from 1.2 s to about 15 ms (estimate).
- **Risk:** none for the values; `state.cloud` keeps its type if (b) concatenates lazily (the TSDoc example reads `state.cloud.length`).
- **Effort:** small for (a), small to medium for (b) (the same persistent-log helper as DR-11).

### DR-6. The sparse direct solver keeps rows as Maps and applies eliminations from an array of objects

- **Where:** `dynamics/ode/_sparse-lu.ts:15-72` (`sparseLu`: a `Map` per row, a `Set` per column, one `{target, source, factor}` object
  per elimination) and `:76-88` (`sparseLuSolve` walks the op objects and iterates the Maps); `dynamics/pde/_linear.ts:7-31`
  (`csrApply` copies its input three times; `shiftedLu` builds triplet arrays, then `sparseLu`). Users: `ode/_bvp.ts:198,247,272`,
  `pde/finite-difference.ts:269`, `pde/finite-element.ts:285-334,444`, `pde/fokker-planck.ts:109,242,394`.
- **Evidence:** the 5-point Laplacian shifted by the identity on an m by m grid (1681 unknowns at m = 41, 67,280 eliminations,
  68,961 stored entries): a solve takes 0.8 ms (minimum; median 1.0) and the factorisation 125 ms (minimum; median 154). Over typed
  arrays (the eliminations as three arrays, the upper triangle in compressed rows, the same operations in the same order) a solve takes
  0.134 ms (minimum; median 0.147), 6 to 7 times less, and the solution is identical element by element (checked). The factor
  alone, one run each: 82 ms at 441 unknowns, 327 ms at 1681, 1.0 s at 3721, 3.9 s at 6561, with a solve of 1.1, 2.8, 7.3 and
  73 ms. A 2-D Crank-Nicolson heat run at 41 by 41 for 200 steps takes 633 ms (median; 520 minimum) against 32 ms for the explicit
  scheme; its profile has `sparseLuSolve` 38%, `sparseLu` 19% and `shiftedLu` 5% of the whole profile, and `csrApply` and the
  state's history spread most of the rest. A grid of N by N in natural order is banded with half-bandwidth N, so a banded factor
  costs about n*N^2 operations (2.8 million at 41 by 41: a few milliseconds) and each solve 2*n*N (0.14 million).
- **Who pays:** every implicit PDE stepper on a 2-D grid (heat, diffusion, Fokker-Planck, finite elements) and every boundary
  value problem; the cost rises steeply with the grid: by extrapolation of the single runs above, a 200-step run at 81 by 81 would spend about 4 s factoring and 15 s solving.
- **Fix:** two tiers. (a) Pack the factor after `sparseLu` (the ops into typed arrays; `upper` into compressed rows plus a diagonal
  array) and run the solve over those: bit-identical, 6 to 7 times on the solve, a few lines. (b) For the structured grids, a
  banded factorisation: `numerics/linalg/_banded.ts` already has the factor-once pair for symmetric positive definite bands
  (`bandedLdlKernel`, `bandedLdlSolveKernel`), and a banded LU with partial pivoting is the missing sibling of `bandedSolveKernel`
  (core file; the `TODO(numerics/sparse)` at the top of `_sparse-lu.ts` asks for a general sparse direct solver in
  `numerics/sparse`, which has none). Also make `csrApply` one pass into a preallocated output.
- **Expected gain:** the heat run 1.5 times from (a) (the solves are 38% of it), about 2.3 times with (b) and the factor, more once
  DR-11 removes the history spread; at 81 by 81 the whole run goes from about 19 s to under half a second with (b) (estimate).
- **Risk:** (a) none. (b) changes the last bits of solutions (a different elimination order), the accepted category of the
  2026-11-28 decisions; pinned trajectories are regenerated.
- **Effort:** small for (a), medium for (b).

### DR-7. The tabular agents copy the Q table and the visit counts on every update

- **Where:** `agents/_tabular.ts:147-151` (`withEntry`: `table.slice()` then one write); `agents/tabular.ts:87-101` (`towards`
  copies `Q` and, for a real step, `visits`); `tabular.ts:765` (Dyna-Q: one `towards` per planning step), `:687-690` (the model's
  `lastTried` and `reward` tables), `:264,272,385,648,853`.
- **Evidence:** Q-learning per step: 2.9 to 4.3 us on FrozenLake (64 entries), 4.9 to 6.1 us on GridWorld, 22.7 us at 2000 steps and
  28.3 us at 32,000 on Taxi (3000 entries). A pair of `slice`s of 3000 doubles costs 11.7 us in isolation (1.9 us at 64 entries, 125 us at 30,000), so
  about 12 of the 28 us of a Taxi step is the copy; `withEntry` is the top self-time function of the profile (16% of a whole
  profile that includes the process start-up) with the collector at 9%. Dyna-Q with 50 planning steps: 765 us a step at 1000
  steps and 703 us at 4000 (each planning update copies `Q`, 24 KB). SARSA(lambda): 20 us at 1000 steps, 42 us at 16,000.
  Prioritised sweeping: 82 us a step at 1000 steps and 262 us at 4000 (its state also carries a queue and predecessor lists; the growth with the step count suggests they are copied per step too, not profiled). Monte
  Carlo control, which updates once per episode, 1.8 us a step.
- **Who pays:** every tabular method on a state space of a few hundred states or more (Taxi, grid worlds, the Dyna and
  sweeping demonstrations); the cost per step is proportional to the table, so a 100 by 75 grid with 4 actions (30,000 entries)
  pays about 125 us a step in copies.
- **Fix:** tier 1, no interface change: take one working copy at the top of `update` and let `towards` mutate it, so a Dyna-Q step
  copies twice instead of 100 times (and the model tables once). Tier 2: a paged persistent table (pages of 64 doubles and a page
  index, as `rl/buffers.ts` does for items: one page and the index copied per write, about 0.2 us at 3000 entries, estimate), which removes the
  remaining copy of plain Q-learning; the exposed `Q` becomes a table with a getter and a `toArray` (O2 and O3 share the helper).
- **Expected gain:** Dyna-Q 5 to 10 times (estimate: 700 us to under 100 us); plain Q-learning on Taxi about 1.9 times with
  tier 2 and 10 times at 30,000 entries (both estimates from the calibrated copy cost); SARSA(lambda) about 2 times (estimate).
- **Risk:** none for the values (the same arithmetic); tier 2 changes the type of the state's tables (a decision, O3).
- **Effort:** medium.

### DR-8. `TabularMdp` stores every transition as a dense `nS * nA * nS` array, and exact policy evaluation is a dense solve

- **Where:** `rl/mdp.ts:72,117` (`new Float64Array(nS * nA * nS)` in the constructors); `backup` loops over all successor states;
  `policyChain` builds a dense `nS * nS` matrix; `policyEvaluation` at `:492-505` is `solve` on a dense matrix, and
  `policyIterationAlgorithm` (`:537`) runs it at every step; `occupancyMeasure` (`:630-649`) the same.
- **Evidence:** Taxi (500 states, 6 actions, 12 MB of transitions): value iteration to 1e-8 takes 46 ms (19 sweeps, 2.4 ms a
  sweep: 1.5 million multiply-adds at 1.6 ns each, over a model with one to a few successors per state-action pair: Taxi is nearly deterministic);
  one exact `policyEvaluation` 60 ms; `policyIteration` 1160 ms (about 19 evaluations), 25 times value iteration on the same
  problem, where policy iteration usually needs fewer sweeps. FrozenLake 8 by 8 value iteration 17 ms. The array is nS^2*nA doubles:
  800 MB at 5000 states and 4 actions, so a 70 by 70 grid world is impractical to build.
- **Who pays:** every dynamic-programming demonstration beyond a few hundred states, and the planners that build an MDP from a
  model (`mdpFromModel`: 1.8 ms on Taxi, fine).
- **Fix:** store the transitions as successor lists per state-action pair (compressed rows: offsets, successor, probability), with
  the dense array kept as a lazily built view for callers that read `transitions` directly; loop `backup` over the successors;
  build `Ppi` as compressed rows; evaluate exactly with a sparse direct solve (DR-6's packed solver moved to `numerics/sparse`, as
  its TODO says) or with the existing `numerics/sparse` Krylov solvers when the caller allows 1e-10.
- **Expected gain:** per value-iteration sweep about 50 times and policy evaluation 20 to 60 times on Taxi (estimate: the work is
  proportional to the transitions, 3000 to 9000 against 1.5 million); memory from nS^2*nA to the number of transitions.
- **Risk:** the sweeps are bit-identical if the successors are visited in the same order (zero entries add 0); the exact
  evaluation by a different solver changes the last bits.
- **Effort:** large (the representation is read by the agents, the planners and the exposition records).

### DR-9. Fields and forces are built from tensor operations on tiny arrays

- **Where:** `dynamics/named-systems.ts:14` (`components`: `split(y, n).map(sum)`) and the fields at lines 47, 78, 98, 127, 160, 210
  and 242 (each `stack`s tensor expressions); `dynamics/celestial/nbody.ts:137-142` (`force` from [n, n, d] difference tensors);
  `dynamics/synchronisation.ts` (`kuramotoField` on a network: `sum(mul(adjacency, sin(sub(expandDims(...)))))`);
  `dynamics/mechanics.ts:41,205` (`lagrangianField`, `doublePendulumField`, by autodiff).
- **Evidence:** per call, a Lorenz field takes 18.6 us, van der Pol 7.3 us (5.7 us with the field prebuilt) and Lotka-Volterra
  6.5 us, against 0.36 us for one 0-d add, 3.3 us to stack three scalars and 13 ns to index a value. Whole runs of `solveIvp` on
  Lorenz over [0, 20] at rtol 1e-6, the library field against a field that reads `y.data` and returns
  `fromStorage(Float64Array.of(...), [3])` (what a concrete fast path would do); minimum and median: RK45 (5108 evaluations)
  125 and 160 ms against 2.9 and 20 ms; DOP853 (4178) 38 and 152 against 2.5 and 6.3; Radau (15,038) 742 and 1118 against 46 and 72;
  BDF (5695) 319 and 356 against 48 and 187; LSODA (19,683) 839 and 1138 against 216 and 353. The profile of the tensor-field runs
  is the field: `concat` 17%, `split` 5%, `normaliseAxes` 5%, `reduce` 4%, `slice` and `gatherStrided` 6%. The time is proportional
  to the evaluations (RK45 at 1706, 5108 and 18,008 evaluations: 9.8, 64 and 258 ms, 6 to 14 us each). The n-body
  force (one evaluation) takes 5.0, 9.2 and 140 us at 3, 10 and 50 bodies against 0.21, 0.71 and 14.7 us for a direct loop; an RK4
  step 56, 69 and 822 us. `kuramotoField` with an adjacency at n = 800 takes 11.7 ms an evaluation (640,000 pairs at 18 ns, about
  2 ns in a loop, estimate); the all-to-all form is already the linear mean-field identity (1.6 us at n = 800). The double pendulum takes 35 us
  a call (a 10 s run, 3938 evaluations, 30 ms): the autodiff route is fine at that size.
- **Who pays:** every `solveIvp` (and sensitivity, Lyapunov and bifurcation work over an ODE) on a named system, and the N-body
  demonstrations. A single solve is 0.1 to 1 s, so the cost shows as lag on an interactive page and as a multiplier on ensembles.
- **Fix:** give each named system a concrete path: when the argument is not traced (`isTraced`, `tensor/traced.ts:66`) compute over
  `y.data` and return `fromStorage(...)`; keep the tensor expression for traced values, because the field has to stay
  differentiable for `fieldJacobian`, the adjoint and the Lyapunov routines. One helper next to `combine` in `dynamics/ode/_vec.ts`
  (`concreteField(typed, traced)`) and, per system, one test that compares the two paths on random inputs and one traced call.
  Keep the operations and their order (the same `pow` where the tensor path has one) so the results are bit-identical.
- **Expected gain:** 8 to 40 times per solve (the typed-field runs above are the ceiling); the n-body force 10 to 25 times.
- **Risk:** bit-identical expected; two copies of each formula can drift (the comparing test guards that). The 2026-11-28 decision
  "scalar paths for the dynamics maps: not now" was about the maps (one call per iteration, the site keeps its loops); a field is
  called thousands of times per solve, which is why it is asked again here (O5).
- **Effort:** medium (about 20 fields, one helper).

### DR-10. The iLQR and DDP backward pass and line search run in tensor operations on 1 by 1 to 4 by 4 matrices

- **Where:** `dynamics/control/trajectory.ts:140-210` (`backward`: per time step `rowsTensor`, `transpose`, about twenty `matmul`s, two
  `solve`s, `cholesky`, `symmetricPart`, `toFlat`) and `:214-250` (`lineSearch`: about six tensor operations per step over the
  batch of step sizes); `dynamics/control/_model.ts:44` (`stepDerivatives`, the batched autodiff of all steps: fine).
- **Evidence:** `ilqr` on a pendulum (2 states, 1 control, torque bounds through tanh): horizon 15 takes 8.1 ms (minimum; median
  16.2), 30 takes 51.9 ms and 60 takes 437 ms (median 472; 100 iterations, the cap, not converged): 4.7 ms an iteration, 78 us per
  time step. `stepDerivatives` for all 60 steps takes 0.29 ms, so about 4.4 ms of an iteration is the backward pass and the line
  search. The profile is tensor overhead: `allocate` 5%, `wrap`, `rowsTensor` (`rows.flat()` then `f64`), `f64`, `binary`,
  `matrixViews`, `concat`, `gatherStrided` and `squeeze` at 1.5 to 3% each; `backward` itself 1.3%. `ddp` at horizon 15: 24 ms
  (iLQR 8.1). A flat loop over 2 by 2 matrices costs 2 to 5 us a step.
- **Who pays:** every iLQR and DDP call and every MPC loop that calls one per control step (horizon 30 to 100, 4 to 12 states).
- **Fix:** write the recursion over typed arrays with `numerics/linalg/blas.ts` (`dgemm`, `dgemv`) and the `cholesky` and
  triangular kernels: one flat array per step for the derivatives, no tensors inside the loop, and the same for the batched rollout
  of the line search. The derivatives stay in autodiff; the model's own dynamics and cost (the caller's tensor code) stay as
  they are, which sets the floor of an iteration at about 2 model calls per step.
- **Expected gain:** the backward pass about 15 times; a whole iteration 2.5 to 3.5 times (estimate).
- **Risk:** last bits (a different order of the matrix products), the accepted category; pinned iLQR trajectories are regenerated.
- **Effort:** medium.

### DR-11. Growing histories are spread into a new array on every step

- **Where:** the PDE steppers `dynamics/pde/finite-difference.ts:147-148`, `finite-volume.ts:284`, `finite-element.ts:450`,
  `fokker-planck.ts:258` and `spectral.ts:448-449` (`ts: keep ? [...s.ts, t] : s.ts`, `us: ... [...s.us, u]`); `games/learning.ts:117,214`
  (`plays: [...s.plays, play]`, and `counts` rebuilt each round); `dynamics/filtering/changepoint.ts:261-267` (seven arrays per
  step in `bocpdAlgorithm`) and `:443-448` (`peltAlgorithm`: `[...s.F]`, `[...s.last]`, `[...s.prunableAt]` and `[...s.admissible, ...]`,
  whole arrays of length n copied at each of n steps); `dynamics/filtering/particle.ts:346-350` (`means`, `ess`, `resampled`, `history`, `weights`); `information/stream-coding.ts:775,848`
  (`output: [...s.output, symbol]`, the decoder algorithms).
- **Evidence:** heat equation in 1-D, 101 nodes, explicit scheme: 18.6 ms at 1000 steps, 92 ms at 4000 and 1116 ms at 16,000
  (median; 5.0 times then 12 times for four times the steps; linear from the first figure would be 297 ms, so 3.8 times too much at
  the long end); Crank-Nicolson the same (19.8, 96 and 1340 ms); with `every = 100` 4000 steps take 68 ms against 96. The profile
  of a long heat run has `step` at 45% self time (the spread) and the collector at 11%. Fictitious play on matching pennies takes
  3.5 us a round at 2000 rounds, 6.0 at 8000 and 62.8 at 32,000 (2.0 s in all, 18 times per round). PELT on a series of n points takes 0.6 ms at 500 points, 6.7 ms at 2000 and 82 ms at 8000 (1.2, 3.4 and 10.2 us a point): each
  of its n steps copies three arrays of n + 1 entries, 192 million element copies at n = 8000, about 70% of that run (estimate
  from the copy rate), and about 9 s of copying at 10^5 points against a pruned recursion that is itself close to linear. The
  bootstrap particle filter
  (N = 500) stays flat at 220 to 240 us a step up to T = 1600: spreading a few thousand pointers is cheap, and the knee is at about
  10^4 steps. `rangeEncoderAlgorithm` run by `runAlgorithm` takes 0.58, 1.08 and 2.9 us a symbol at 500, 2000 and 8000 symbols; the
  decoder 0.76, 1.62 and 4.34.
- **Who pays:** long runs of the iterative sessions (a PDE run of 10^4 steps or more, fictitious play of 10^4 rounds or more, an
  online changepoint run over a long series) and every checkpointing run.
- **Fix:** one append-only persistent log, the two-level chunk design of `rl/buffers.ts` (`bufferAdd` copies one chunk and the chunk
  index) with a numeric flavour (Float64Array chunks) for rows; the history is materialised once, in `observe` and the result.
  Old states stay valid, which the checkpoint and replay contract needs, so the shortcut of pushing in place (see DR-17c) is not an
  option. Home: `lib/trace/` or `lib/base/`, the owner's choice (O2).
- **Expected gain:** the quadratic term goes: 3.8 times at 16,000 heat steps, 18 times per round at 32,000 rounds of fictitious
  play, and the sessions stay linear past 10^5 steps.
- **Risk:** none for the values; the state fields change type (`state.us` and `state.plays` are read by tests and examples).
- **Effort:** medium (one helper, nine sites).

### DR-12. Datalog keys facts by their printed form and joins by scanning a whole predicate

- **Where:** `logic/_relations.ts:8` (`factKey = termToString`), `:20-25` (`Store.add` builds the key for every fact), `:45-57`
  (`match` copies a `Map` per binding), `:128` (`joinRule` scans every fact of a predicate for each body atom);
  `logic/datalog.ts:354,359,372` (the semi-naive rounds).
- **Evidence:** transitive closure of a chain of n edges (n^2/2 facts): 2.4 ms at n = 20, 15 ms at 40 and 124 ms at 80: 6 then 8.3
  times per doubling where the number of facts grows 4 times, so the join work is cubic in n; with an index on the bound argument it
  would be n^2. The profile: `Store.add` 14% self time and the printer (`writeCompound`, `isAlnum` with a regular expression per
  character class check, `isPlainAtom`, `writeArg`, `write`) another 26%, so a third or more of the run is building the string key.
- **Who pays:** every Datalog program with a recursive rule over more than a few dozen facts (reachability, ancestors, graph
  queries).
- **Fix:** (a) key facts by a structural form that does not go through `termToString` and its quoting rules (functor, arity and
  the leaves joined, or constants interned to integers); (b) index each predicate by its first argument (or the argument bound at
  the call) so `joinRule` looks the bound atom up instead of scanning; keep insertion order inside a bucket so the order of derived
  facts and the recorded derivations (provenance) do not change.
- **Expected gain:** 1.5 to 2 times from (a) at n = 80; the cubic term goes with (b): 10 times or more at n = 400 (estimate).
- **Risk:** none if the order of facts is kept (it is observable in the model listing and in the provenance).
- **Effort:** medium.

### DR-13. The adaptive range and arithmetic coders rebuild their cumulative counts for every symbol

- **Where:** `information/stream-coding.ts:45-85` (`model`: `rebuild` makes a new cumulative array of K + 1 entries after every
  symbol, and `update` also calls `bump`, which copies the counts and runs a pairwise sum over them) and `:103` (`rangeOf` sums the
  counts below a symbol).
- **Evidence:** adaptive `rangeEncode`: 0.06 us a symbol at K = 4, 0.45 at 64 and 1.9 at 256 (14.8 ms for 32,000 symbols at
  K = 64, 62 ms at K = 256); `arithmeticEncode` 0.5 us at K = 64; the decoders 0.42 and 0.47 us. That is about 7 ns per alphabet
  entry per symbol: O(K) where the arithmetic needs O(log K). A byte alphabet codes at 0.5 MB/s.
- **Who pays:** byte-oriented adaptive coding (K = 256), the usual case for text and for compression-ratio demonstrations; a 1 MB
  input takes 2 s.
- **Fix:** keep the counts and their cumulative sums in a Fenwick tree (update and prefix sum O(log K), `find` by descent), halve
  the counts when the total passes the limit as now (a rare O(K) rebuild).
- **Expected gain:** about 9 times at K = 256 and 2 times at K = 64 (estimate).
- **Risk:** none (integer arithmetic; the coded bytes are identical).
- **Effort:** small. The output spreads of the decoder algorithms (lines 775, 848; DR-11) belong to the same change, as the same
  file.

### DR-14. Exact online changepoint detection costs O(T) per step

- **Where:** `dynamics/filtering/changepoint.ts` (the run-length posterior has one entry per possible run length, updated at every
  observation).
- **Evidence:** `bocpd` with a normal model of known variance: 12.2 us a step over T = 200, 16.5 over 800 and 35.2 over 3200 (113 ms);
  with the normal-gamma model 23.7, 32.2 and 69.2 us (221 ms). The step cost grows by about 8 ns per run-length cell, so a series of
  10^5 points takes about 40 s. (PELT, the offline method, is linear in its work but copies its state arrays at every step: DR-11.)
- **Who pays:** online change detection on long series (10^4 points and more).
- **Fix:** an option `truncate` that drops run lengths below a probability floor, as the standard practical form does; the exact
  path stays the default. (The `past` spreads at lines 261-267 are DR-11.)
- **Expected gain:** the step cost is bounded by the live run lengths (often tens): 10 to 100 times at T = 10^4 (estimate).
- **Risk:** the truncated result differs from the exact one by at most the floor; with the default off nothing changes (O7).
- **Effort:** small.

### DR-15. Silhouette and Dunn build the whole n by n distance matrix

- **Where:** `metrics/cluster-validity.ts:74` (`silhouettes`: `distances(x, c.n, ...)` builds the full `[n, n]` matrix through
  `cdist`, then one pass per row) and `:242` (`dunnIndex`).
- **Evidence:** `silhouetteScore` takes 0.8 ms at 250 points, 12.3 ms at 1000 and 254 ms at 4000: 16 times the pairs but 20 times
  the time, as the 128 MB matrix leaves the cache; `dunnIndex` the same (252 ms at 4000). At 10,000 points the matrix is 800 MB and
  at 20,000 it is 3.2 GB. The other validity indices are linear (Calinski-Harabasz 1.7 ms at 16,000 points).
- **Who pays:** silhouette-based choice of the number of clusters on a few thousand points or more, the usual clustering workflow.
- **Fix:** compute the distances in row blocks (256 rows against all points, through the same `cdist`), accumulate the per-cluster
  sums as now and drop the block: memory O(block * n), the same arithmetic per element. Check that `cdist` gives the same value
  for an element whatever the block it is in; the traced pairwise-distance work now in the core may change `cdist`, so coordinate.
- **Expected gain:** memory n^2 to block * n, so no limit on n; time about 2 times at 4000 points (cache).
- **Risk:** none expected (the sums over j keep their order).
- **Effort:** small.

### DR-16. The default lag of `largestLyapunovExponent` comes from a direct DFT

- **Where:** `dynamics/nonlinear.ts:454-470` (`rosensteinDefaults`: the mean frequency of the power spectrum of the zero-padded
  series, computed by a double loop with a sine and a cosine per term).
- **Evidence:** `largestLyapunovExponent` with the defaults takes 4.5 ms at n = 400 and 18.3 ms at 800 (4 times for twice the
  points), against 6.6 ms at 800 with an explicit lag and minimum temporal separation: the default estimation is two thirds of the
  call and quadratic, about 3 s at 10,000 points (estimate).
- **Who pays:** any call that leaves the lag and separation to the defaults (the common one).
- **Fix:** use the FFT of `numerics/fourier/fft.ts` (`rfft`; it exists) for the spectrum; the estimate is a ratio of sums over
  the spectrum, so only the last bits move, and `Math.ceil` of the result could flip on a boundary: compare on the fixtures' series.
- **Expected gain:** 3 times at n = 800 and several hundred times at 10^4 (estimate).
- **Risk:** low (last bits of the spectrum; a boundary case in the `ceil`).
- **Effort:** small.

### DR-17. Smaller items

- **(a) Boids scan all pairs** (`dynamics/flocking.ts:140`): 0.4 ms a step at 150 boids (the default), 8 ms at 600 and 119 ms at 2400,
  about 20 ns a pair (the `wrap` with a `Math.round` per axis). A uniform grid with cells of size `radius` makes it linear at a
  fixed density: 10 to 20 times at 2400 boids (estimate); the sums over neighbours change order, so the last bits change.
- **(b) `kuramotoField` on a network** (`dynamics/synchronisation.ts`): 11.7 ms an evaluation at n = 800 with a dense adjacency; a
  typed loop (about 2 ns a pair) or the compressed-row `spmv` for a sparse network. Part of DR-9.
- **(c) `orbit` mutates its state** (`dynamics/maps.ts:246`: `s.points.push(...)` inside `step`). It is the fast way (0.4 us a step)
  and a correctness note rather than a cost: the contract is immutable states, and a replay from a checkpoint shares the array. The
  log of DR-11 is the safe form.
- **(d) `kalmanFilter` solves twice** per update (the gain, then the normalised innovation): the update takes 35.6 us against 4.4 us
  for the predict (n = 4, p = 2); one factorisation could serve both, about 20% of the update (estimate). T = 200 takes 7.7 ms.
- **(e) `particle.ts:319` converts the weights with `Array.from(wPrev)`** each step: small.
- **(f) `parse` of a sum of n terms** is superlinear: 12, 17 and 65 us a term at n = 20, 80 and 320 (probably a left fold that
  flattens again at each `+`); not investigated.
- **(g) `sampleEntropy`, `approximateEntropy` and `kdeEntropy`** are quadratic as their definitions are (67 to 72 ms at 4000 points,
  141 ms at 2000); no fix offered.

## 3. Fix batches

Each batch is one agent's work, in files no other batch touches, in order of value. "Decision" refers to section 4. Every batch
runs only its own tests, one worker, niced (the standing order).
1. **Logic** (DR-2, DR-1, DR-12). Files: `logic/unify.ts`, `logic/resolution.ts`, `logic/_relations.ts`, `logic/datalog.ts` and their
   tests. The largest gain per hour: 107 to 182 times on list programs, a crash removed, Datalog's cubic join gone. Decision O1 for
   the form of DR-1 (the recommended form changes display text only and can start at once).
2. **Exact algorithmic fixes with identical results** (DR-3, DR-16, DR-4, DR-13, DR-15). Files: `dynamics/nonlinear.ts` (DR-3, DR-16),
   `survival/concordance.ts` (DR-4), `information/stream-coding.ts` (DR-13 and the two decoder-algorithm output spreads of DR-11),
   `metrics/cluster-validity.ts` (DR-15). No decision. Each has a prototype or a reading showing identical output; each test keeps
   the old implementation in the test file and compares on random inputs (counts for concordance, `logR` and `logC` for the dimension,
   a round trip for the coders).
3. **Chaos game** (DR-5). File: `dynamics/fractals/ifs.ts`. Step (a) (no copy once the cloud is full) and a chunk list local to the
   file need no decision; the shared log of batch 8 can replace the chunk list later.
4. **Sparse solves** (DR-6). Files: `dynamics/ode/_sparse-lu.ts`, `dynamics/pde/_linear.ts`. Tier (a), packing the factor, is
   bit-identical and needs no decision. Tier (b) adds a banded LU kernel to `numerics/linalg/_banded.ts` (core file; coordinate with
   the numerics agent) and chooses banded or sparse in `shiftedLu`: O8.
5. **Tabular agents** (DR-7). Files: `agents/_tabular.ts`, `agents/tabular.ts`. Tier 1 (one working copy per update, in place
   inside it) needs no decision; tier 2 (paged persistent tables) waits for O2 and O3.
6. **Concrete fields** (DR-9, DR-17b). Files: `dynamics/named-systems.ts`, `dynamics/celestial/nbody.ts`,
   `dynamics/synchronisation.ts`, `dynamics/ode/_vec.ts` (the helper), and `dynamics/epidemics.ts` if it follows the same pattern (not
   read). Decision O5.
7. **Control** (DR-10). Files: `dynamics/control/trajectory.ts`, `dynamics/control/_model.ts`. Decision O6 (last bits).
8. **Histories** (DR-11, DR-14, DR-5 (b)). The log helper in the core (`trace/` or `base/`), then `dynamics/pde/finite-difference.ts`,
   `finite-volume.ts`, `finite-element.ts`, `fokker-planck.ts`, `spectral.ts`, `games/learning.ts`, `dynamics/filtering/changepoint.ts`,
   `dynamics/filtering/particle.ts`. Decisions O2 and O7. It touches no file of batches 1 to 7 except `ifs.ts` (after batch 3).
9. **MDP** (DR-8). Files: `rl/mdp.ts` and its readers (`agents`, `rl/planning`, the exposition builders that read `transitions`).
   Decision O4. It uses the packed sparse solver of batch 4, moved to `numerics/sparse`.
10. **Small items** (DR-17a, DR-17d). Files: `dynamics/flocking.ts`, `dynamics/filtering/kalman.ts`. Last bits change in the boids.

Batches 1, 2, 3, 4 (tier a) and 5 (tier 1) need no decision and can run now, one agent at a time; 6 to 9 wait for the answers below.

## 4. Decisions the owner needs to make

Changes in the last bits fall under the acceptance of 2026-11-28 (where the fixtures' tolerance tiers hold, pinned trajectories
regenerated in the same change); O6 and O8 only need the scope confirmed.
- **O1. Event goals in Prolog (DR-1).** Recommendation: resolve each event's goal with a node budget (default 200, an option to
  raise it) and add an `events: false` switch; the text of events of ordinary goals does not change, goals above the budget show an
  ellipsis. Against: a display change for large goals. The alternative is to leave it, which keeps list programs quadratic.
- **O2. The append-only log (DR-5, DR-7 tier 2, DR-11).** Recommendation: one persistent log in the core (two-level chunks, as
  `rl/buffers.ts`), the state holds the log and `observe` and the result materialise arrays, home `lib/trace/`. For: removes a
  quadratic term from nine sessions and keeps checkpoints valid. Against: the state's field types change (tests and examples read
  `state.us`, `state.plays`, `state.cloud`).
- **O3. Tabular tables (DR-7).** Recommendation: tier 1 now (no interface change); tier 2 (the paged table) with O2. For tier 2:
  plain Q-learning and large grids lose the last copy. Against: `Q` stops being a `Float64Array` for readers.
- **O4. `TabularMdp` representation (DR-8).** Recommendation: successor lists with the dense array as a lazily built view, and
  exact policy evaluation by a sparse direct solve. For: 20 to 60 times on policy evaluation and no n^2 memory. Against: the largest
  change of this review; readers of `transitions` need the view; the exact solve changes last bits.
- **O5. Two code paths per named system (DR-9).** Recommendation: yes, a typed path for concrete values and the tensor path for
  traced ones, with one comparing test per system. For: 8 to 40 times per solve. Against: two copies of each formula; the
  2026-11-28 "scalar paths: not now" for the maps (this asks for fields, which are called thousands of times per solve).
- **O6. iLQR over typed arrays (DR-10).** Recommendation: yes, after batch 6 settles the pattern. Last bits change.
- **O7. BOCPD truncation (DR-14).** Recommendation: add the option, default off. Against: an approximation in the library; with the
  default off nothing changes.
- **O8. Banded factorisation for structured grids (DR-6 b).** Recommendation: yes: a banded LU kernel beside `bandedSolveKernel` in
  the core, and the TODO's general sparse direct solver in `numerics/sparse` when O4 needs it. Last bits of PDE solutions change.

## 5. Overlap with the core reviews and the concurrent core work

Named so that the core agents hold them; none is repeated as a finding here.
- **AT-3** (sessions observe every step, `solveIvp`'s state spread per step): the whole-run figures of DR-6 and DR-9 include it.
- **Small-tensor overhead** (`docs/perf/small-tensor-overhead.md`): DR-9 and DR-10 are that cost seen from the caller (0.2 to 2 us per
  operation). A cheaper operation helps both but cannot reach a typed loop (a Lorenz field is about 20 operations: 5 us at 0.25 us
  each against 0.5 us), so the caller-side fixes stand.
- **`numerics/linalg/_banded.ts`** (core): the banded LU kernel of DR-6 (b) belongs there; `numerics/sparse` has no direct solver
  (DR-6, DR-8), as the TODO at the top of `dynamics/ode/_sparse-lu.ts` says.
- **Traced pairwise distances** (core, in progress): DR-15 calls `cdist` in blocks; if `cdist` changes, the block form must keep
  giving the same value per element.
- **FFT** (merged): DR-16 uses `numerics/fourier/fft.ts`.
- **A persistent append-only log** (core, `trace/` or `base/`): DR-5, DR-7 and DR-11; `rl/buffers.ts` is the pattern to lift.
- **Reverse-mode Jacobians** (`autodiff/transforms.ts`, in progress) and the matrix-equation and spectral routines
  (`numerics/linalg`): nothing in this area waits for them; `stepDerivatives` (iLQR) is cheap as it is (0.29 ms for 60 steps).

## 6. Looked at and found fine

Figures are minima or medians of CPU time on the loaded machine; "linear" means a scale run at three sizes showed a flat cost per
unit.
- **ODE solvers.** `solveIvp` with a field over typed arrays, Lorenz over [0, 20] at rtol 1e-6: RK45 2.9 ms (minimum; median 20),
  DOP853 2.5 ms, Radau 46 ms, BDF 48 ms, LSODA 216 ms. The step machinery (`ode/_vec.ts` `combine`, `_step.ts`) is not the cost:
  with a tensor field the time is proportional to the evaluations (DR-9).
- **Filtering.** `kalmanFilter` (n = 4, p = 2): 7.7 ms for T = 200 (38 us a step; linear), `rtsSmoother` 3.9 ms,
  `extendedKalmanFilter` and `unscentedKalmanFilter` 30 to 37 us a step, flat from T = 50 to 800; the bootstrap particle filter
  0.44 us per particle and step (N = 500, T = 100: 21 ms; N = 2000: 93 ms). PELT is in DR-11.
- **Control.** `lqr` with 20 states and 2 inputs 1.5 ms; `recedingHorizon(linearMpc)` 0.42 to 0.6 ms a control step (horizon 10,
  2 states, input bounds), linear in steps. The `ilqr` derivative pass is cheap (DR-10).
- **Maps and nonlinear time series.** Logistic orbit 0.4 to 0.8 us a step, Hénon 3.1 to 3.9 us, `lyapunovExponents` (Hénon, a QR per
  step) 22 us a step and flat, `bifurcationDiagram` 230 to 290 us a parameter (600 iterations). These support the 2026-11-28
  decision to leave the maps alone. `recurrenceQuantification` 2.3 ms at 400 points and 8.4 to 10 ms at 800, `delayEmbedding`
  0.3 to 0.6 ms at 800.
- **PDE.** Explicit and Crank-Nicolson 1-D heat 18 to 20 us a step at 1000 steps and 101 nodes (the history spread aside, DR-11);
  explicit 2-D, 41 by 41, 200 steps 32 ms (95 ns a node and step).
- **Automata, lattices and fractals other than DR-5.** Life 64 by 64 0.2 ms a generation (49 ns a cell), 256 by 256 3.5 to 4.3 ms;
  elementary rules linear in the cells; escape-time 200 by 150 pixels 0.42 ms an iteration (14 ns per pixel and iteration);
  lattice Boltzmann 64 by 32 0.31 ms a step; lattice gas 64 by 64 0.09 to 0.14 ms a step. All linear in steps.
- **Mechanics and systems.** The double pendulum field 35 us a call (autodiff of the Lagrangian), a 10 s RK45 run 30 ms; the
  Kuramoto all-to-all field 1.6 to 3.2 us an evaluation, linear in n.
- **Environments and RL.** 41 environments, none failed: step 2.7 to 15.6 us, render 9 to 376 us. `trainAgent` with a policy on
  CartPole adds 0.5 to 0.84 us a step over the environment, with checkpoints on or off alike; tabular Q-learning on FrozenLake
  2.9 to 4.3 us; GAE 0.01 to 0.02 us an element at 10^5; `mctsAlgorithm` 14 to 19 us a simulation (CartPole, depth 25) and 29 to
  31 us (FrozenLake), flat from 100 to 3200 simulations; replay buffers are chunked and persistent. `valueIteration` on Taxi 46 ms
  and `mdpFromModel` 1.8 ms are fine at that size (DR-8 is about what comes next).
- **Games.** CFR on Kuhn poker (58 nodes) 21 us an iteration; on Leduc (9457 nodes, 936 information sets) 3.1 to 3.4 ms, which is
  0.33 to 0.36 us a node, linear in iterations; CFR+ the same; the Leduc `gameTree` builds in 3.4 ms.
- **Logic.** Random 3-SAT at ratio 4.0: CDCL 0.13 ms (30 variables), 0.24 ms (60), 6.6 ms (90); DPLL 0.7, 10.5 and 29.6 ms;
  WalkSAT 0.85 ms at 60 and 28 ms at 90 (at 30 variables it spent its whole flip budget, 755 ms, probably because the instance is
  unsatisfiable: DPLL and CDCL finish it in under a millisecond; an incomplete search does that by design). Propositional
  `isValid` on 16 variables 0.02 ms, `models` 30 to 48 ms and `truthTable` 21 to 32 ms (65,536 rows, 0.3 to 0.5 us a row).
  Prolog's base speed, apart from DR-1, is about 2.6 us per inference with the event left unresolved (the prototype: naive reverse of 40, 861 inferences, in 2.3 ms; 7.6 to 9.4 ms today).
- **Causal.** IPW 1.7 to 6.2 ms, AIPW 2.4 to 7.8 ms, matching 2.6 to 10.5 ms and regression adjustment 0.1 to 0.4 ms at 500 and
  2000 rows: linear in n.
- **Survival.** Kaplan-Meier 0.15 ms at 500 rows and 3.2 ms at 8000; log-rank 3.6 ms at 8000; Cox 5.4 ms at 500, 30 ms at 2000 and
  396 ms at 8000 (211 of them the concordance, DR-4; the rest of the fit 185 ms); AFT the same shape.
- **Anomaly.** Isolation forest (100 trees) 38 ms at 1000 rows and 81 ms at 4000; LOF 11 ms at 1000 and 55 ms at 4000.
- **Data** (1e5 rows by 8 columns). `xyClasses` 0.5 ms, `shuffleRows` 9.8 ms, `trainTestSplit` 12.4 ms, `stratifiedSplit` 20.5 ms,
  `batches` 9 ms, `epochBatches` shuffled 14.8 ms, `bootstrap` 25.7 ms, `weightedRandomSampler` 1.4 ms, `concatRows` 0.5 ms,
  `describe` 132 ms (1.3 us a row, the slowest and still linear). All linear; the earlier review's CSV and `.npy` figures stand.
- **Metrics.** `adjustedRandScore` 7.5 ms at 10^5, `averagePrecisionScore` 68 ms at 10^5, Calinski-Harabasz 1.7 ms at 16,000,
  `wordErrorRate` and `rougeL` 26 and 15 ms for sentences of 1600 words (the quadratic dynamic programme of the definition),
  `bleuScore` 0.2 ms per sentence of 120 tokens, SSIM 3.1 ms at 128 by 128, `frechetDistance` 8.9 ms at 64 dimensions, `boxIou`
  1600 by 1600 13.6 ms (5 ns a pair). Silhouette and Dunn: DR-15.
- **Information.** Deflate 0.06 us a byte, inflate 0.01, LZ77 0.4 to 1.2 us, LZ78 and LZW 0.1 us, BWT 0.5 to 0.6 us, move-to-front
  0.14 us a symbol, all linear; Lempel-Ziv complexity 38 ms at 16,000 symbols (mildly superlinear); `transferEntropy` 1 us a sample;
  `channelCapacity` 50 by 50 26 ms. The adaptive coders: DR-13.
- **Symbolic.** Simplifying a polynomial sum 2 to 14 us a term, `expand` of (x+1)^16 0.3 ms, `diff` 6 to 13 us, `integrate` and
  `solve` on small cases about 5 us, `toLatex` 0.04 to 1.2 us a term. `simplify(diff(product of n sine factors))` takes 39 ms at
  n = 3 and 124 ms at n = 5; its profile is flat (`makeMul` 15%, collector 9%, `makeAdd` 7%, `evalComplex` 4%), so there is no cheap
  win; canonical-form hash-consing would be a design change and is not proposed.
- **Exposition.** `seal` (`exposition/_check.ts`) copies and checks each number in one pass and builds the path strings only when a
  value fails; `pooledRanks` and `rankCounts` for 4 chains of 5000 draws take 7 ms.

## 7. Not measured

- `simulatePid` and `nonlinearMpc` (my first call was wrong and was not repeated), the adjoint and BVP internals other than the
  sparse LU they share, `identification` and the SDE solvers.
- Markov logic, the first-order provers, answer sets and inductive logic programming (read only, no timings); the `causal`
  discovery algorithms (only the estimators were timed); the neural agents; `games` beyond CFR, fictitious play and Shapley (read).
- `data/modifiers` (images, features, leaks), `data/archives` and the CSV readers (covered by the earlier review);
  `information` Reed-Solomon (the call failed on its arguments).
- All times are CPU time on a machine with a load average of about 26; shares of profiles include process start-up, so they
  understate the share of the run. Gains marked "estimate" are reasoned from a measured cost per unit of work, not prototyped.
