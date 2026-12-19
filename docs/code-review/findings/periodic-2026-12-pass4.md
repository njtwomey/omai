# Periodic engine review, December 2026: pass 4, area 2, agents, search, reinforcement learning and anomaly detection

Worktree agent-rv4-agents (main at 801f32ddc), read and probed in place on 2026-12-19. Nothing in any repository was
changed. Probes and their outputs are in /private/tmp/claude-501/s/270216840478/scratchpad/review/probes/pass4/ (run
with nice -n 19, node --no-maglev, one at a time). Python references are gymnasium 1.4.0, scikit-learn and networkx
from the repository's .venv, run with `python -I`; pyod is not installed. Paths are relative to
packages/engine/src/lib. Pass 3 is review/pass3.md (P3-xx); pass 2 is P2-xx; the design review is D1 to D9.

## 1. Summary

**The scope is 74,000 lines in six domains, and the numbers are right where they were checked.**
- Sizes: agents 27,700 lines, rl 13,000, search 15,100, environments 10,200, anomaly 6,800, games 6,900.
- Indexed items: 80 agents, 75 algorithms, 19 estimators and 63 registered environments.
- Exact solutions agree with their references:
  - Value iteration, policy iteration, modified policy iteration and exact policy evaluation match a solve of
    gymnasium's own transition tables on FrozenLake 4x4 and 8x8, CliffWalking (also slippery) and Taxi-v4, to 3e-13
    for PI and 3e-11 for VI.
  - The Gittins index matches an independent dynamic programme to 4.5e-10 on 24 cases, among them the textbook
    0.7029 and 0.8699.
  - LOF (training, novelty and threshold) and the kNN detectors match scikit-learn to 3e-15.
  - UCS, A*, IDA*, BFS and bidirectional search match networkx on a random digraph.

**The agent base works when it is used, but no library agent uses it.**
- With tabular agents, defineAgentMethod and agentSession pass every repeatability check: the same seed gives the same
  run, seek equals advance, a fork continues the straight run, and a fork on a new seed branches. A fork at the live
  step is safe too, because the rl journals keep the states immutable.
- The tape shows the decisions (act/_), the values (learn/_), the observation and action, and frames. That is enough
  to play an episode.
- But all 80 agents are option bags, built as plain Agent objects. The base is used only by tests, not by any agent,
  example or page. There is no table of agents and no hyperparameter space.
- Options are not checked: a misspelt `alpah`, a negative alpha and gamma 2 are all accepted.
- Run through the base, three defects appear:
  - PPO and MaskablePPO throw at their first update.
  - `logs: 'all'` throws for every agent that is not tabular (23 of the 31 sampled).
  - The planners cannot run in it at all.

**Wrapping an environment loses its truth.** `make` adds a time limit, and the time limit drops `model` and
`oracle`. On a made environment the dynamic-programming agents throw "has no model", mctsAgent throws, and
runBandit throws "has no oracle". The agent base always builds through `make`, so it can never host a planner, and
its tape never shows the distance to the optimum, even for environments whose optimum is known.

**A core bug surfaces here: forking at the step a session has reached shares the live state.**
- trace/session.ts:641 and 681-682 hand the fork the state object the parent is still using.
- The algorithms that change their state in place are corrupted. The Algorithm contract allows this, and in this
  scope banditAlgorithm, search's MCTS, local search and CSP backtracking all do it.
- A bandit session of 60 pulls ends with 90. An MCTS root has 60 visits where it should have 40.

**The end-status rule has not reached search, games or best-arm identification.** About 15 algorithms end 'stopped'
for their own outcomes: an exhausted search, a spent expansion budget, a local optimum, an infeasible CSP, a
best-response cycle. Pass 3 found the same in ensembles (P3-07).

**Three MCTS implementations.** search/adversarial.ts, rl/planning.ts mctsAlgorithm and rl/planning.ts gameMcts. The
last is a hidden loop, not an Algorithm.

**Smaller defects.**
- A tabular policy of the wrong length, or with an action out of range, is accepted, and the values are silently
  zero or written into the wrong state.
- Gittins agents at discount 0.999 take 8 s a pull.
- UCS accepts negative costs and returns a wrong path.
- RBFS has no cycle check and gives up where IDA* succeeds.

Counts: 8 design issues; 16 defects (4 bugs, 5 risks, 7 nits): 14 CONFIRMED by probe, 1 confirmed by reading (P4-14) and 1 PLAUSIBLE (P4-15). 7 decisions.

## 2. The map

### 2.1 What the domains hold

| Domain                                            | Lines (no tests) | Indexed                                                                                               | Test files | Golden files | Named in a golden test                                                        |
| ------------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------- | ---------- | ------------ | ----------------------------------------------------------------------------- |
| agents                                            | 27,721           | 80 agents, 14 algorithms, 3 estimators, 2 tables                                                      | 61         | 7            | 17 of 80 agents                                                               |
| rl                                                | 12,975           | 15 algorithms, 39 functions, 1 table (contracts, MDPs, training loop, wrappers, MCTS, Gittins, POMDP) | 36         | 7            | the MDP solvers, returns, wrappers, evaluation, off-policy, Gittins           |
| search (planning/ 1,936, evolutionary/ 2,919)     | 15,126           | 40 algorithms, 19 functions                                                                           | 34         | 9            | 21 of 39 algorithms                                                           |
| environments                                      | 10,247           | 57 structures, 63 registered environments                                                             | 25         | 6            | classic control, toy text, gridworlds, games, multi-agent, continuous control |
| anomaly                                           | 6,814            | 16 estimators, 4 algorithms, 1 dataset                                                                | 22         | 6            | 7 of 13 detectors                                                             |
| games (extensive-form/ 1,676, normal-form/ 2,128) | 6,949            | 12 algorithms                                                                                         | 19         | 6            | (not reviewed in depth)                                                       |

Gaps in reference coverage:
- Every deep agent: the policy-gradient golden covers the objectives, not the agents.
- The planner agents, bandits beyond the four strategies in bandits.golden, and the model-based agents.
- Local search and the metaheuristics, D* Lite, LRTA* and HTN.
- Half-space trees, the matrix-profile and change-point detectors, the autoencoder detector and the extended
  isolation forest.

### 2.2 Dependencies

- agents is a leaf: nothing in lib imports it. It imports rl (44 files), environments (6) and games (1).
- rl is imported by environments (18), agents (44), datasets, search and tune.
- search is imported by problems (5), patterns and tune. anomaly is imported only by covariance (outlierFlags for the
  elliptic envelope).
- No file in scope imports another domain's private file. agent-base.ts now imports the public
  estimator/bases/session-verbs.ts; stage 5's _session.ts import is gone. No banned calls are present.
- Apps and examples: examples/qlearning and examples/bandit run agents through trainAgent and banditAlgorithm. No app
  page imports omai-engine/anomaly.

### 2.3 What the tape shows

| Run                                                     | Per step                                                                                                                                                                                                                                                     | Plays the run?                                               |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| agent base (defineAgentMethod, agentSession), step unit | act/* (state, action values, probabilities, explored), learn/* (Q table, visits, TD error, epsilon), rl/observation, rl/action, frame, agent/<stat>, episode return and length at episode ends, eval/episode (derived), value and action maps (tabular only) | yes, except the reward of each step (not a path of the base) |
| agent base, episode unit                                | the same channels, holding the last step of each episode                                                                                                                                                                                                     | episodes only                                                |
| trainAgent                                              | reward, return, agent stats, frames, episodes; replayEpisode rebuilds any episode from checkpoints                                                                                                                                                           | yes                                                          |
| banditAlgorithm                                         | arm, reward, pseudo-regret from the oracle, estimates, counts                                                                                                                                                                                                | yes                                                          |
| value, policy and modified policy iteration             | delta or actions changed, start value, V per sweep                                                                                                                                                                                                           | yes                                                          |
| planner agents                                          | act/values; the solve runs in init on its own run (valueIterationAgent) or a private openRun (sweepingPlannerAgent)                                                                                                                                          | the plan, no                                                 |
| PPO, A2C, TRPO                                          | means over the update's minibatches (losses, KL, clip fraction, entropy)                                                                                                                                                                                     | the epochs, no                                               |
| MCTS (search, rl)                                       | per simulation: root visits and values, the path (search)                                                                                                                                                                                                    | yes; gameMcts: no (not an Algorithm)                         |
| search algorithms                                       | frontier, explored set, expansions                                                                                                                                                                                                                           | yes                                                          |
| anomaly detectors                                       | the fit's own channels (trees, neighbours, LOF stages, training curve) and the score per query                                                                                                                                                               | yes                                                          |

## 3. What works and should be kept

- **Exact MDP solvers** (mdp.mjs against mdp_ref.py, a value iteration to 1e-14 over gymnasium's env.unwrapped.P):

  | Environment, gamma                         | VI max error (sweeps)         | PI max error (iterations)  | exact PE of the optimal policy |
  | ------------------------------------------ | ----------------------------- | -------------------------- | ------------------------------ |
  | FrozenLake-v1, 0.9 / 0.99                  | 6.6e-12 (179) / 2.8e-11 (704) | 6.6e-14 (6) / 2.8e-13 (7)  | same as PI                     |
  | FrozenLake8x8-v1, 0.9 / 0.99               | 6.8e-12 / 3.0e-11             | 6.8e-14 / 3.1e-13          | same                           |
  | CliffWalking-v1 (and slippery), 0.9 / 0.99 | 0 / 0 (slippery 1.4e-11)      | 1.8e-15 (slippery 8.5e-14) | same                           |
  | Taxi-v4, 0.9 / 0.99                        | 0 (19)                        | 8.9e-15 (17)               | same                           |
  - The greedy policies agree with gymnasium's wherever actions are not tied.
  - Modified policy iteration converges for m = 1, 5 and 50.
  - Edge cases (mdp-edges.mjs):
    - An absorbing state with an entry reward gives V = 10 for the 1/(1-0.9) loop, as it should.
    - Zero rewards converge in one sweep.
    - gamma = 1 with a loop that never ends: VI ends completed after its budget with converged false, and PI and exact
      PE refuse with "singular when the policy never terminates".
    - A NaN reward ends diverged.
- **Gittins** (bandit.mjs against gittins_ref.py, which bisects a backward recursion to depth 200 to 6000):
  - gittinsIndex matches on 24 cases (discount 0.5 to 0.995; posteriors (1,1), (2,1), (1,2), (5,5), (1,10),
    (0.5,0.5)) to 4.5e-10. gittinsIndices for many arms matches to 4e-10.
  - The cap of 2000 on the horizon costs 2e-6 at discount 0.999.
  - F12 holds: agents/gittins.ts is gone, and gittinsBernoulli reads rl.
- **The agent base's repeatability** (agentbase.mjs, agentfork.mjs). Q-learning on FrozenLake:
  - The same seed gives the same returns and Q; another seed differs; a run without a seed repeats.
  - Seek to step 120 equals advancing to 120. fork(120) continues exactly; fork(120, seed 99) differs. A fork at the
    live step leaves the parent on its straight course.
  - The episode unit equals the step unit; agentSession equals trainAgent.
  - The end is completed with "all 40 episodes are done", or "maximum number of iterations (300) reached".
  - The rl journals (rl/_history.ts) make the long histories immutable at no quadratic cost. They are the model for
    P4-01's fix in bandits.
- **Bandits** (bandit.mjs, bandit2.mjs):
  - For UCB1, Thompson, epsilon-greedy, Gittins and EXP3: same seed same, other seed differs, and a session without a
    fork equals runBandit.
  - A fork from a past step continues exactly.
  - One arm and zero rewards behave (zero regret, round-robin start).
- **Anomaly detectors against scikit-learn** (anomaly.mjs against anom_ref.py, 200 rows in three groups):
  - LOF: the training factors to 2.7e-15. The threshold at contamination 0.05 is 2.02052128163337, equal to
    -offset_. The training labels are identical to fit_predict. Novelty scores match to 8.9e-16, with the same labels.
    The 'auto' threshold of 1.5 gives the same labels.
  - kNN distance (largest and mean): 8.9e-16.
  - Isolation forest (300 trees): Spearman 0.985 with scikit-learn's scores, and the same range (0.377-0.781 against
    0.372-0.798). The same key repeats.
  - Identical rows: LOF gives 1 everywhere and 2.83e10 for one stray point, and the isolation forest gives 0.5; all
    equal to scikit-learn.
  - Empty data, one row and NaN are refused with clear messages. Contamination 0, 1 and 0.6 are refused.
- **Path search against networkx** (search.mjs against search_ref.py: 40 nodes, 105 weighted edges, 36 reachable
  targets):
  - UCS, A* (h = 0), IDA* and RBFS (where RBFS ends, see P4-11) give the Dijkstra costs.
  - BFS and bidirectional search give the hop counts.
  - Unreachable targets end with status failure.
- **The detector bases.** Every anomaly estimator is on the iterative or one-call base of stage 6, with checked
  options, label flags in one dtype (outlierFlags) and one threshold rule.
- **Option tables where they exist:** banditStrategies, sweepOrders, preferenceObjectives, and the games' integrators,
  order samplers and dominance rules.

## 4. Design issues, ranked

### 4.1 The agents are outside the estimator contract

**What.**
- Stage 6 gave every estimator a session, one way to construct, checked options and `with`.
- The 80 indexed agents are `Agent` objects made by factories over option bags. Their hyperparameters have no space,
  and their options are not checked (P4-05).
- There is no table of agents, apart from banditStrategies for bandits.
- The agent base (agents/agent-base.ts: defineAgentMethod and agentSession) has the session, seek, fork, probes and
  value maps. It is used by tests only: agent-base.test.ts, tabular.sessions.test.ts, estimator/bases/bases.test.ts,
  trace/query.test.ts and rl/_history.test.ts.
- No agent, example or app opens a session on an agent. The two examples call trainAgent and banditAlgorithm.

**Evidence.**
- grep: defineAgentMethod and agentSession have no callers outside tests.
- statsweep.mjs runs 31 agents through agentSession:
  - PPO and MaskablePPO throw at their first update (P4-03).
  - Every agent that is not tabular throws with `logs: 'all'` (P4-04).
  - The planners cannot be hosted at all (P4-02).
- misc.mjs: `qLearning(env, { alpah: 0.9 })` and `ppo(env, { hiden: [4] })` silently use the defaults.

**Consequence.**
- A page that lets a viewer pick "the agent" and play its training has to write its own particular.
- The checks the estimators get (the observables rules R1-R14, options, end status) never run on the agent base with
  anything other than a tabular agent. That is why P4-03 and P4-04 went unnoticed.

**Options.**
- (a) A method per agent (qLearningMethod, ppoMethod, ...) on the base. That is 80 wrappers.
- (b) Agent tables by family, like banditStrategies: tabular control, value-based deep, policy gradient,
  actor-critic, planners, bandits. Each entry has a Space of its knobs and builds the agent over an environment. One
  generic `agentMethod({ environment, agent })` takes the environment from the registry and the agent as a mode of a
  table.
- (c) Keep the factories, and add an observables case table that runs every agent through agentSession on a small
  environment (R1-R14, plus stats ⊆ metrics).

**Recommendation.** (b) with (c).
- For: agents get the shape of the rest of the engine (a configuration, slots filled from tables, a session), and pages
  only compose. The conformance table catches every defect in 5.1 to 5.4.
- Against: deep agents have structured options (networks, optimisers) that need a small Space of their own (hidden
  sizes, learning rate, optimiser as a mode). About 80 table entries to write.

### 4.2 Environments lose their truth when they are made

**What.**
- The truth of an environment lives on the object `create()` returns: its model (gymnasium's P table, which planners
  and mdpFromEnv read) and, for bandits, its oracle (pseudo-regret).
- `make` (rl/gym.ts:86) wraps every environment with a step limit in `timeLimit` (rl/wrappers.ts:69-89). timeLimit
  builds a new environment without `model` and `oracle`, and its state becomes `{ inner, t }`.
- Other wrappers do keep the model: wrappers.ts:42-43 (the keepModel path of the action and reward maps) and 589-603.
- The registry's tags (family, episodic, actions, observations) do not say which environments have a model or an
  oracle.

**Evidence.**
- misc.mjs and planners.mjs: make(frozenLake).model is undefined, while create().model is present.
- valueIterationAgent(make(frozenLake)) throws "FrozenLake-v1 has no model", and so does defineAgentMethod over
  'frozenLake'.
- mctsAgent on make(frozenLake) throws "transitionModel: state undefined".
- make(bernoulliBandit) has no oracle, so runBandit throws "has no oracle or discrete arms".

**Consequence.**
- The planners and the bandit regret cannot run through the agent base or the registry.
- No tape of a learning agent shows how far it is from the optimum, although the engine solves FrozenLake, CliffWalking
  and Taxi exactly (section 3).
- For bandits the engine does show it (pseudo-regret). For MDPs it does not.

**Options.**
- (a) timeLimit forwards the model, with states mapped to and from `{ inner, t }`, and the oracle. Truncation does not
  change an MDP's transitions.
- (b) Tags `model` and `oracle` in the registry.
- (c) A derived path of the agent base, `eval/optimality-gap`: V*(start) less the greedy policy's exact value, by
  policyEvaluation, when the model exists.

**Recommendation.** All three.
- For: environments become datasets with truth, as the generators are, and an agent's tape shows learning against the
  optimum.
- Against: a model over the wrapped state needs care for wrappers that change observations. The keepModel rule exists
  for exactly that.

### 4.3 What a played run cannot show: the step's reward and the loops inside learn

**What.**
- **The base's contract is copied, not derived.** AgentPath (agent-base.ts:106) is written by hand. It has no per-step
  reward or return, although trainingAlgorithm declares `reward` and `return` (rl/training.ts, trainingChannels).
  `logs: 'all'` on a session shows act/_, learn/_, the observation and action and frames, but not the reward of the
  step (agentbase.mjs).
- **Hidden loops.**
  - PPO's epochs and minibatches run inside `learn` (agents/_on-policy.ts:526-609); only their means reach the tape.
  - TRPO's conjugate gradient and line search run the same way.
  - valueIterationAgent and policyIterationAgent solve the model in `init` (agents/planning.ts:211-221), on a run of
    their own with no parent.
  - sweepingPlannerAgent steps value iteration on a private openRun (planning.ts:352-367). Its sweeps are recorded
    nowhere but its own residual channel.
  - gameMcts (rl/planning.ts:363) is a plain loop, not an Algorithm.

**Consequence.**
- A player cannot show what each step was worth.
- The part of the agent that does most of the work (the update, the plan) cannot be stepped, sought or seen.
- The planners' values are not a value map (P4-04), although they are the canonical value map.

**Options.**
- (a) Derive the base's contract from trainingChannels and add `reward`.
- (b) Run inner loops under the step with `parent: ctx.run`, as stage 6 did for one-call fits: the planners' solve,
  PPO's epochs (one inner step per minibatch) and TRPO's line search.
- (c) gridMaps reads TabularPlanState (V, policy) as well as Q tables.

**Recommendation.** All three.
- For: the tape plays every part of an agent, which is the repository's main promise (show training over time).
- Against: inner runs make tapes larger when they are switched on; the default can keep them off.

### 4.4 Mutable state and forks

**What.**
- The Algorithm contract lets a step change its state in place (trace/session.ts:337-342).
- In this scope these do so:
  - banditAlgorithm pushes onto its histories (agents/bandits.ts:1472-1474).
  - search's mctsEngine grows the tree in place (search/adversarial.ts:863-926).
  - localAlgorithm sets `s.move` and pushes `s.history` (search/local.ts:212-218).
  - CSP backtracking pushes `s.stack`.
- rl takes the other path: journals (rl/_history.ts) keep every state immutable and are branch-safe.
- A session's fork at the reached step starts from the live object (P4-01).

**Consequence.** Any of the in-place algorithms corrupts its parent when forked where it stands. That is the natural
fork in a player ("what if from here").

**Options.**
- (a) Fix trace: detach the state (codec round trip) whenever a fork starts at the reached step.
- (b) Make the in-place algorithms immutable: journals for histories, copy-on-write trees.

**Recommendation.** (a) now, as it is one line in the core and covers every algorithm. Then (b) for the bandit
histories, using the journal that exists.
- For: the contract stays as it is documented.
- Against: one serialisation per fork at the reached step, which is cheap next to the run.

### 4.5 Three Monte Carlo tree searches

**What.**
- search/adversarial.ts mctsEngine: Game, mutable tree, an Algorithm, 1000 simulations by default.
- rl/planning.ts mctsAlgorithm: Env as model, immutable copies, chance branching, an Algorithm, 200 simulations.
- rl/planning.ts gameMcts: AecEnv, mutable, a plain loop, 200 simulations.
- gameMctsAgent and alphaZeroAgent stand on gameMcts.
- The three handle NaN, exploration constants (sqrt 2 against 1.5 under PUCT) and priors each in their own way.

**Consequence.** Three implementations to keep right, and one of them is invisible to the tape. A fix in one (the NaN
skip, for example) does not reach the others.

**Options.**
- (a) One engine over a small simulator interface (actions, step, terminal, player), with adapters from Game, Env and
  AecEnv. gameMcts becomes that Algorithm run to its budget.
- (b) Keep two: single-agent with chance nodes, and multi-player games. Make gameMcts an Algorithm.

**Recommendation.** (a).
- For: one tested engine, and every search on the tape.
- Against: chance nodes and per-player returns must both fit one node type, and AlphaZero is refactored.

### 4.6 The end-status rule in search, games and best-arm identification

**What.** 'stopped' is used for the algorithm's own outcomes:
- search/_engine.ts:158-175: an exhausted search, a depth cutoff, the expansion budget.
- local.ts:219-229 and 916-921: a local optimum.
- csp.ts:520 and 826-839: no consistent assignment, or the attempt budget.
- and-or.ts:287-289, refinement.ts:406, replanning.ts:472 and 775-777, prm.ts:300, rrt.ts:425, graphplan.ts:307,
  htn.ts:190 and adversarial.ts:353.
- games/learning.ts:381: best responses that cycle.
- agents/best-arm.ts:229: the budget spent with no arm recommended.

**Evidence.** search.mjs:
- A* to an unreachable node ends "stopped: the search space is exhausted and no goal was found".
- A* with maxExpansions 2 ends "stopped: maximum number of node expansions (2) reached".
- Hill climbing at its optimum ends "stopped: no move improves on the current state".
- An infeasible CSP ends "stopped: no assignment satisfies every constraint".

**Consequence.**
- A reader cannot tell a search that was interrupted from one that proved there is no solution.
- This is the same family as P3-07 and P3-08, so the conformance rule P2-D3(b) would fail across search.

**Recommendation.** Use the end statuses this way:
- solved: converged;
- a local optimum: converged (its own stop test held);
- an exhausted space, an infeasible CSP, a cycle of best responses: completed, with the reason;
- a budget: completed, with the reason;
- stopped: only from outside.

For: one rule across the engine. Against: about 20 run schemas and their digests change.

### 4.7 Reference coverage

**What.**
- 17 of 80 agents, 21 of 39 search algorithms and 7 of 13 anomaly detectors are named in a golden test.
- The probes of this pass show that references are cheap where they exist:
  - gymnasium's P tables for every toy-text and gridworld planner;
  - scikit-learn for LOF and kNN;
  - networkx for path search;
  - a short dynamic programme for Gittins;
  - pysat for any SAT work (installed).

**Recommendation.** Fixtures from these:
- VI, PI and MPI on the gymnasium tables, which also pins the environments' models;
- the planner agents' greedy policies;
- LOF with contamination and novelty;
- kNN largest, mean and median;
- UCS, A*, IDA* and bidirectional search on a random digraph;
- Gittins on a small grid of posteriors.

For: they would have caught P4-07 and P4-10, and they pin what is right today. Against: oracle work.

### 4.8 Validation is uneven across the scope

**What.**
- The estimators validate everything: anomaly refuses NaN, empty data and bad contamination with clear messages.
- The rl and agent constructors validate little:
  - tabularMdp checks transition rows but not the initial distribution, the discount or empty action sets.
  - Policies are not checked for length or range.
  - Agents take any option (P4-05, P4-07, P4-09).
  - UCS accepts negative costs (P4-10).

**Recommendation.** checkOptions and shape checks at the public edge of rl and agents, as stage 6 did for the
estimators. This is part of decision P4-D1.

### Note on parked rule debt

Hand-built arrays in the scope:

| Pattern                       | Count | Of which in agents | rl  | games | environments |
| ----------------------------- | ----- | ------------------ | --- | ----- | ------------ |
| `new Array<number>(n).fill`   | 128   | 36                 | 9   | 51    | 26           |
| `new Float64Array(`           | 172   | 83                 | 34  | 46    | 1            |
| `Array.from({ length`         | 228   | 56                 | 45  | 42    | 37           |
| `readonly number[]` in source | 1,196 | 517                | 178 | 152   | 145          |
- TabularMdp's fields are Float64Arrays, and gridMaps recognises a tabular agent by `Q instanceof Float64Array`
  (agents/_agent-base.ts:27-32).
- In rl/mdp.ts itself, policyIterationAlgorithm starts from `new Array<number>(nS).fill(0)` while
  modifiedPolicyIterationAlgorithm uses `toFlat(zeros([nS]))`.
- The tensor lane the owner started owns this debt. Nothing here is urgent apart from the type test in gridMaps, which
  ties the value maps to one array type.

## 5. Defects, ranked

### P4-01. A fork at the reached step shares the live state with its parent

- Where: trace/session.ts:641 (`if (t === now.t) return now.state`) and 681-682 (`const state = forkOptions.edit
  === undefined ? at : ...`). Area 1, surfaced here.
- Category: repeatability. Severity: bug. CONFIRMED.
- Failure (bandit2.mjs):
  - A banditAlgorithm session (Thompson, 60 pulls) is advanced 30 steps. fork(30, seed 9) is advanced, then the parent
    is advanced. Both end with 90 actions instead of 60.
  - In bandit.mjs the parent grew from 30 to 40 while only the fork moved.
  - search's mctsAlgorithm, forked at step 40 and the fork advanced 20, leaves the parent's root with 60 visits.
  - A fork from a past step (from a checkpoint) is correct.
- Reference: the Session.fork contract, "with no seed ... it continues exactly". The parent must not change.
- Fix: start every fork from `detached(at)`, which already exists at session.ts:655, when `t === now.t`. Add a
  session test with an algorithm that changes its state in place.

### P4-02. make and timeLimit drop the environment's model and oracle

- Where: rl/wrappers.ts:69-89 (timeLimit returns no model or oracle); rl/gym.ts:86 (make always applies it);
  agents/agent-base.ts:213-220 (the base always makes).
- Category: design and correctness. Severity: bug. CONFIRMED.
- Failure (planners.mjs, misc.mjs):
  - valueIterationAgent(make(frozenLake)) throws "FrozenLake-v1 has no model".
  - A defineAgentMethod with valueIterationAgent over 'frozenLake' throws the same.
  - mctsAgent(make(frozenLake)) throws "transitionModel: state undefined" in trainAgent.
  - runBandit(make(bernoulliBandit)) throws "has no oracle or discrete arms".
- Reference: the agents' own documentation ("An environment with a tabular model"), and the keepModel rule of the
  other wrappers (wrappers.ts:42-43).
- Fix: timeLimit forwards `model` (over `{ inner, t }`, or with toState mapping to inner) and `oracle`; see 4.2.

### P4-03. PPO and MaskablePPO cannot run in the agent base

- Where: agents/_on-policy.ts:607 (`stats['earlyStop']`, not in METRICS at _on-policy-agent.ts:50);
  agents/agent-base.ts:324-329 (logs every stat, with no check that the contract has it).
- Category: observability. Severity: bug. CONFIRMED.
- Failure (statsweep.mjs, ppo.mjs): agentSession(env, ppo(env)) on FrozenLake or CartPole throws "log: the contract has
  no path 'agent/earlyStop'" at the first update. trainAgent hides this, because it writes a stat only when the policy
  wants it.
- Fix:
  - Declare earlyStop in METRICS.
  - The base logs `agent/<name>` only for declared metrics, or a conformance rule checks that the stats are a subset
    of the metrics for every agent.

### P4-04. logs 'all' throws for every agent that is not tabular, and the planners have no value map

- Where: agents/agent-base.ts:365-376. agent/value-map and agent/action-map are declared for every agent, and their
  compute throws through mapsOf. The session only skips a compute that returns undefined (stage 6, item 1).
  agents/_agent-base.ts:27-32 recognises only Q tables.
- Category: observability. Severity: bug. CONFIRMED.
- Failure (statsweep.mjs): 23 of 31 agents throw "only tabular agents have value and action maps" with
  `logs: 'all'`. Among them are all bandits, DQN variants, policy gradients, SAC, TD3, DDPG and the random agent.
  agentSession with valueIterationAgent on a created FrozenLake throws the same (planners.mjs).
- Fix:
  - Declare the map paths only when gridMaps of the initial state is defined, or return undefined.
  - Read TabularPlanState and SweepingPlanState (V, policy) as maps.

### P4-05. Agents accept unknown and out-of-range options without a word

- Where: every agent factory in agents/. There is no checkOptions call. Estimators have had one since stage 6.
- Category: design. Severity: risk. CONFIRMED.
- Failure (misc.mjs):
  - qLearning(env, { alpah: 0.9 }) runs with alpha 0.1.
  - ppo(env, { hiden: [4] }) runs with [64, 64].
  - qLearning with alpha -1 is accepted.
  - qLearning with gamma 2 trains to a maximum Q of 2720 and ends completed.
  - This review's own probes passed `epochs` to PPO (the option is `nEpochs`) and nothing complained.
- Fix: checkOptions with names and ranges in each factory, or a Space per agent family (4.1).

### P4-06. Gittins agents near a discount of one take seconds a pull

- Where: agents/bandits.ts:589-603. The horizon is ceil(log 1e-3 / log discount), and each newly met posterior is
  solved by bisection over that horizon. banditStrategies offers discount up to 0.999 (bandits.ts:1549).
- Category: performance. Severity: risk. CONFIRMED.
- Failure (bandit.mjs): runBandit with gittinsBernoulli at discount 0.999 takes 118 s for 15 pulls on three arms
  (horizon 6,905).
- Fix: cap the table's discount at 0.99, cap the horizon as gittinsIndex does (2000; the cap costs 2e-6), or tabulate
  indices for integer posteriors once.

### P4-07. Tabular policies of the wrong length or with actions out of range are accepted

- Where: rl/mdp.ts:170-178 (`probabilities`: `pi[s * nA + p] = 1` with no range check, and missing states give zero
  rows); policyIterationAlgorithm (its start policy is not checked).
- Category: correctness. Severity: risk. CONFIRMED.
- Failure (mdp-edges.mjs):
  - policyEvaluation on FrozenLake with the policy [0, 1] (2 entries for 16 states) returns 16 zeros.
  - policyIteration with { policy: [0] } returns the policy [0] for a 16-state MDP.
  - A start policy of all 7s, in a 4-action MDP, writes each state's mass into the next state's action 3 for the
    first evaluation (PI then recovers).
  - modifiedPolicyIterationAlgorithm does check the length and throws "shape". The three siblings disagree.
- Fix: one check, shared by the three: length nStates, integer actions in [0, nActions), probability rows that sum to
  one.

### P4-08. Search, games and best-arm identification end 'stopped' for their own outcomes

- Where: see 4.6.
- Category: observability. Severity: risk. CONFIRMED (search.mjs: A*, hill climbing, CSP); the rest by reading.
- Fix: as 4.6.

### P4-09. tabularMdp and value iteration take MDPs they cannot solve

- Where: rl/mdp.ts:72-106 (tabularMdp) and 285-329 (valueIterationAlgorithm).
- Category: correctness. Severity: nit. CONFIRMED.
- Failure (mdp-edges.mjs):
  - With no actions, valueIteration returns V = [-Infinity, -Infinity], policy [-1, -1], converged false, with no
    error.
  - gamma 1.5 is accepted and runs 1749 sweeps to Infinity; gamma -1 is accepted.
  - An initial distribution of [0.3] is accepted, while a transition row that does not sum to one is refused.
- Fix: refuse nActions 0, gamma outside [0, 1], and an initial distribution that does not sum to one.

### P4-10. Uniform-cost search and A* accept negative step costs and return a wrong path as solved

- Where: search/uninformed.ts, search/informed.ts (the best-first engine), and the stepCost check in
  search/_best-first.ts.
- Category: correctness. Severity: nit. CONFIRMED.
- Failure (search.mjs): edges 0→1 (1), 1→2 (-5), 0→2 (0). UCS returns solved, cost 0, path [0, 2]. The path 0→1→2
  costs -4.
- Reference: AIMA's precondition of positive step costs; networkx's Dijkstra raises on a negative weight.
- Fix: refuse a negative step cost when it is generated ("needs non-negative step costs; use Bellman-Ford").

### P4-11. Recursive best-first search has no cycle check on the current path

- Where: search/informed.ts:597-660 (recursiveBestFirstSearchAlgorithm).
- Category: correctness (completeness). Severity: nit. CONFIRMED.
- Failure (rbfs.mjs): on the 40-node digraph, targets 14, 27 and 37 (depth 6 and 7) end 'budget' after 100,000
  expansions with no path. IDA* and UCS solve them (17.105, 16.565, 17.97).
- Fix: skip a successor already on the current path, as AIMA's graph-aware variants and this file's IDA* do.

### P4-12. Value iteration's tolerance bounds the change of a sweep, not the error

- Where: rl/mdp.ts:314-319.
- Category: correctness (documentation). Severity: nit. CONFIRMED.
- Failure (mdp.mjs): with tol 1e-12 at gamma 0.99, V is 3.0e-11 from the exact solution. The bound is
  gamma/(1-gamma) times tol. The reason says "the largest change of a state value fell below the tolerance", which is
  true, but MdpSolveOptions documents tol as the stop for the "largest value change" without the bound.
- Fix: state the bound in the TSDoc, or stop on delta·gamma/(1-gamma) < tol (Puterman's epsilon-optimal rule).

### P4-13. Contamination has two rules

- Where: the anomaly estimators' hyperSpaces (real(0.01, 0.5)), against contaminationThreshold, which accepts (0, 0.5]
  (anomaly/combine.ts:128-131).
- Category: design. Severity: nit. CONFIRMED (anomaly.mjs: 0 and 1 are refused by the space; 0.005 is refused by the
  estimators and accepted by the function).
- Reference: scikit-learn accepts (0, 0.5].
- Fix: one rule, (0, 0.5], in the space.

### P4-14. Outlier scoreSamples has the opposite sign to scikit-learn's method of the same name

- Where: anomaly/combine.ts:61-67 and 106-113. scoreSamples is "higher is more anomalous", while decisionFunction
  follows scikit-learn's sign.
- Category: design. Severity: nit. CONFIRMED by reading.
- Consequence: code ported from scikit-learn (which negates score_samples to get an anomaly score) gets the order
  reversed. The probe had to compare against -score_samples.
- Fix: rename (anomalyScores), or follow scikit-learn's sign and document it. A rename is cheaper, since the
  documentation already says what it is.

### P4-15. The Gittins bisection gives the same reason for every end

- Where: rl/gittins.ts:211 (`reason: (s) => the bracket is ... wide, at most tol`, whatever the status).
- Category: observability. Severity: nit. PLAUSIBLE (read; runAlgorithm's result does not carry the reason, so
  mdp-edges and bandit show only the status).
- Failure: a run cut by its budget before the bracket is narrow enough ends completed with a reason that says the
  bracket is at most tol.
- Fix: return the reason only for converged; at the budget, give the width reached.

### P4-16. The per-step reward is not on the agent base's tape

- Where: agents/agent-base.ts:106-121 (AgentPath) and 340-347 (the contract). trainingAlgorithm's `reward` and
  `return` are not declared there.
- Category: observability. Severity: risk. CONFIRMED (agentbase.mjs: the path list under `logs: 'all'` has no
  reward).
- Fix: as 4.3(a).

## 6. Looked at, nothing found

- The MDP solvers against gymnasium, Gittins against a DP, LOF, kNN and the isolation forest against scikit-learn,
  and path search against networkx: see section 3.
- The agent base's seek, fork, episode unit and end statuses with a tabular agent; agentSession against trainAgent;
  a fork at the live step of an agent (journals).
- Bandits with one arm, with zero rewards, and with the same and another seed.
- tabularMdp with an absorbing state and an entry reward; zero rewards; gamma = 1 with a policy that never ends
  (refused clearly); a NaN reward (diverged).
- The anomaly edge cases: identical rows, one stray row, empty data, one row, NaN, contamination 0, 0.5, 1 and 0.6.
- An inadmissible A* heuristic gives a suboptimal cost (6 against 2), which is the textbook behaviour (isAdmissible
  exists).
- No private cross-domain imports, no Math.random, console or clocks in the scope.
- Not looked at:
  - games in depth (CFR, Lemke-Howson, PSRO, auctions);
  - the deep agents' numbers against stable-baselines3 (not installed; only their repeatability and their running
    through the base);
  - the model-based agents (Dreamer, MuZero, PETS, MBPO);
  - the multi-agent learners;
  - offline RL;
  - imitation and GAIL beyond their goldens;
  - the evolutionary searches;
  - the half-space trees and series detectors beyond their tapes;
  - Bayesian optimisation and BOHB in tune: bayesianOptimisationAlgorithm is an Algorithm, and its acquisition
    maximiser is a closed choice of 'grid' or 'lbfgsb' rather than a solver slot, which is noted, not reviewed.

## 7. Decisions for the owner

**P4-D1. Agents on the estimator contract (4.1, 4.8, P4-03, P4-04, P4-05).**

Recommendation:
- Agent tables by family, each entry with a Space and checked options, and one generic `agentMethod({ environment,
  agent })` on the agent base.
- An observables case table that runs every agent through agentSession (R1-R14; stats ⊆ metrics; `logs: 'all'`
  runs).
- Fix P4-03 and P4-04 first: they are small.

For: one shape for everything that learns; pages compose; the defects of this pass would have been caught. Against:
about 80 table entries; deep agents need small spaces for networks and optimisers.

**P4-D2. Environments keep their truth (4.2, P4-02).**

Recommendation:
- timeLimit forwards model and oracle.
- The registry tags `model` and `oracle`.
- The agent base gets a derived optimality gap where a model exists.

For: planners and bandit regret work through `make` and the registry, and learning curves show the optimum. Against:
a model over a wrapped state needs a mapping. The keepModel precedent exists.

**P4-D3. Fix the fork in trace now (4.4, P4-01).**

Recommendation:
- Detach the state for a fork at the reached step, with a session test that changes its state in place.
- Move banditAlgorithm's histories to rl's journals.

For: one line in the core, and it removes a silent corruption across bandits, MCTS, local search and CSP. Against:
none of substance.

**P4-D4. The tape plays all of an agent (4.3, P4-16).**

Recommendation:
- The base's contract derives from trainingChannels and adds reward and return.
- The planners' solve, PPO's epochs and TRPO's line search run under the step (`parent: ctx.run`).
- gridMaps reads the planners' states.

For: the update and the plan become visible, steppable and seekable. Against: larger tapes when switched on, and
session lengths are unchanged.

**P4-D5. One MCTS (4.5).**

Recommendation: one engine over a simulator interface with Game, Env and AecEnv adapters, as an Algorithm. gameMcts and
AlphaZero use it.

For: one implementation and all of it on the tape. Against: a refactor of AlphaZero and the game agents, and chance
nodes and players must share one node type.

**P4-D6. The end-status rule in search and games (4.6, P4-08, P4-15).**

Recommendation:
- solved and local optima: converged;
- exhausted spaces, infeasible problems, cycles and budgets: completed with the reason;
- stopped only from outside;
- in one pass with P3-D1, under the conformance rule P2-D3(b).

For: one rule for the engine. Against: about 20 run schemas and their digests change.

**P4-D7. Small fixes and fixtures (4.7, P4-06, P4-07, P4-09 to P4-14).**

Recommendation: one lane, each fix with a failing test first:
- policy checks shared by the MDP solvers;
- tabularMdp validation;
- negative step costs refused;
- the RBFS cycle check;
- the VI tolerance documented;
- one contamination rule;
- scoreSamples renamed or documented;
- the Gittins table capped at 0.99.

Then fixtures for:
- VI, PI and MPI on the gymnasium tables;
- LOF and kNN against scikit-learn;
- path search against networkx;
- Gittins on a grid of posteriors.

For: small and local, and the references are cheap. Against: oracle time.

Suggested order:
1. P4-D3 (core, one line).
2. P4-03 and P4-04 (two small bugs).
3. P4-D2.
4. P4-D7.
5. P4-D6, with P3-D1.
6. P4-D1 and P4-D4 together (the agent tables and the base's contract).
7. P4-D5.
