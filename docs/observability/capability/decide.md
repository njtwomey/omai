# Capability view: decision making and search

Area: rl, agents, games, search and planning, evolutionary, tune and Bayesian optimisation, graph algorithms, logic, rules,
patterns, symbolic, information, worlds and environments.

Read from `whitebox-js/.claude/worktrees/agent-jn1-join` (the joined state), 2026-12-17. Paths below are relative to
`packages/engine/src/lib/`. This is a reading of the code: nothing was run and nothing was changed. "Missing" means a search
by several names found nothing. "Size" is the extent of the change: S is a few lines in one or two files, M is small edits in
about ten files or one new module, L is new algorithms or many files.

## 0. The picture in brief

- The typed channels are broad. 78 of 81 agents have learn and act channels (docs/observability/channels.md section 8), and
  nearly every iterative search, game, graph, logic and information algorithm writes a few step metrics and some messages.
- What is recorded is mostly **scores and counters**. What is often left out is **the thing decided** (the action, the point
  evaluated, the genome, the current strategy) and **what was considered and dropped**.
- Derived probes (computed only when asked, from a past state) are almost unused here: three in `rules/estimators.ts`
  (lines 200, 624, 786) and three in `learn/bases/agent.ts` (312, 328, and value and action maps). None in search, games,
  tune, graph or logic.
- "Good" has a shared tag nowhere (`trace/schema.ts:33` has no score or return), and the cost tag `evaluations` is on one
  metric in this area (`tune/bayesian-loop.ts`). Runs of different decision methods cannot be lined up by tag.

## 1. By family

### 1.1 MDP, POMDP, planning, training loop, off-policy evaluation (`rl/`)

| status                | what                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Value, policy and modified policy iteration: `delta`, `startValue`, `V`, `changed`. MCTS over an environment: `rootValue`, `visits`, `values` (`rl/planning.ts:117`). CEM planner: elite and best return. Constrained: reward, cost, multiplier, violation, policy. Training: `reward`, `return`, `evalReturn`, episode end. Replay of any episode with frames (`rl/training.ts:509`). rliable aggregates (`rl/evaluation.ts`). |
| weak                  | The training tape keeps reward and agent statistics but not the transition it builds: observation, action, next observation, terminated (`rl/training.ts:169` to 186). The POMDP solvers report the number of alpha vectors and the value of one belief (`rl/pomdp.ts:472`, 491).                                                                                                                                               |
| computed, not exposed | Alpha vectors (in state). CEM sampling mean and std (`rl/planning.ts:733`). Greedy policy and Q in value iteration (only `V`). Importance weights, their effective sample size and the largest weight in the off-policy estimators (`rl/off-policy-sequential.ts:107`: only value, error and per-step terms come back). Env `info` such as `changed` in the changing maze (`environments/changing-maze.ts:159`).                |
| missing               | A state visitation count over a training run for a general agent. Any "distance from the optimal answer" on a training tape, though `mdpFromEnv` (`rl/mdp.ts`) can give it for tabular environments.                                                                                                                                                                                                                            |

### 1.2 Agents (`agents/`)

| status                | what                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| present               | Rich act side: values, probabilities, bounds, samples, visits, priors, plans, explored flags; learn side: losses, TD error, Q, entropy, KL, clip fraction, explained variance, temperature, multipliers, tabular tables, options, subgoals, bandit posteriors. `query(state, obs, key)` asks any past agent what it would do (`rl/observable-agent.ts:109`).                                                                                                                                                                                                                                                                                                       |
| weak                  | **No channel anywhere for the action taken** (searched `act/action`, `'action':`).`act/state` exists only for tabular, episodic-exploration and off-policy Monte Carlo agents. Bandit and best-arm runs do record the arm. Deep-agent learn channels are one batch mean per step. One quantity has three names across the two loops: `tdError` (training loop, from `stats`), `agent/tdError` (agent method, `learn/bases/agent.ts`), `learn/td-error` (channel); a tape can carry two of them.                                                                                                                                                                    |
| computed, not exposed | Only reachable as untyped `stats`: RND loss and error, ICM forward and inverse loss, distinct counts (`agents/exploration.ts:308`, 413, 557). Not reachable at all: the sampled replay batch and its priorities (`agents/value-based.ts:385`), TRPO line-search trials (computed by `trpoLineSearch`, only a success flag kept, `agents/policy-gradient.ts:655`), the linear bandit covariance. **The whole session surface for agents** (greedy-episode probe, value map, action map, `agentAt`, `policyAt`, `fork`) exists only for a method built with `defineAgentMethod` (`learn/bases/agent.ts:192`); only tests call it. `trainAgent` users get none of it. |
| missing               | Gradient norm on the online deep agents (PPO, DQN, SAC and relatives; the offline ones have it). Ensemble disagreement and model step error on PETS, MBPO, Dreamer, MuZero (the standalone `dynamicsEnsemble` has `query/members`, `agents/learned-dynamics.ts:360`). Win rate or rating of self-play against fixed opponents as a series.                                                                                                                                                                                                                                                                                                                         |

### 1.3 Games (`games/`)

| status                | what                                                                                                                                                                                                                                                                             |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Fictitious play, no-regret, replicator: strategies, regrets, NashConv. CFR and MCCFR: exploitability, average regret, regrets, average policy. PSRO: NashConv, population, mixture. Lemke-Howson pivots and tableaux. Iterated elimination. Sampled Shapley with standard error. |
| weak                  | CFR's **current** strategy is in the state and not a channel (`games/extensive-form/cfr.ts:56`), so last-iterate against average cannot be watched (the one-call `cfr` returns both at the end).                                                                                 |
| computed, not exposed | Instant-runoff rounds come back in the result only (`games/voting.ts`).                                                                                                                                                                                                          |
| missing               | No tape at all for support and vertex enumeration, zero-sum LP, correlated equilibrium, backward induction, sequence form, best response, core and nucleolus, auctions, voting.                                                                                                  |

### 1.4 State-space, adversarial, constraint and planning search (`search/`)

| status                | what                                                                                                                                                                                                                                                                                                                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| present               | Path searches: expanded, generated, frontier, explored, and messages for each expansion (g, h, depth), children, solution, bound. Game search: nodes, cutoffs, value, visit, backup, prune. CSP: assign, conflict, backtrack, revise. GraphPlan levels, facts, mutexes. HTN decomposition. Admissibility and consistency checks as functions (`search/informed.ts:842`). |
| weak                  | Game-tree MCTS records simulations, the visits of the best move and one path (`search/adversarial.ts`, `mctsChannels`), much less than the MDP MCTS in `rl/planning.ts`.                                                                                                                                                                                                 |
| computed, not exposed | Root visits and values per move in that MCTS. Principal variation. CSP domains and prunings (`search/csp.ts:186`). GraphPlan actions per level. Effective branching factor (result only).                                                                                                                                                                                |
| missing               | Re-expansion count. Why a problem has no solution (which goal or constraint could not be met).                                                                                                                                                                                                                                                                           |

### 1.5 Local, evolutionary and swarm (`search/`)

| status                | what                                                                                                                                                                                                                                                                                                                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Value, best, evaluations, temperature, move; GA/GP/ES best, mean, worst; MAP-Elites coverage and QD score; novelty and its archive; NEAT species and size; ant pheromone. (CMA-ES and continuous PSO are in `optim/`, another agent's area.)                                                                           |
| weak                  | GA, ES and GP show three fitness numbers and nothing of the population.                                                                                                                                                                                                                                                |
| computed, not exposed | Population and fitnesses (`search/evolutionary/genetic.ts:209`).**The MAP-Elites archive**, which is the point of the method (`quality-diversity.ts:122` has no archive channel; novelty search has one). NEAT champion. Discrete swarm positions and velocities. Local-search history and beam states. Best ant tour. |
| missing               | Diversity, lineage (which parents and operator made a child), acceptance probability.                                                                                                                                                                                                                                  |

### 1.6 Tuning and Bayesian optimisation (`tune/`)

| status                | what                                                                                                                                                                                                                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Study trials with parameters, pruner decisions, counts. Searches: score, spread, fold scores, rung resource. BO: posterior mean, sd, acquisition, beta. TPE: loss, best, threshold. Schedule simulation: time, incumbent, busy workers. Importance analysis.    |
| weak                  | **The BO and TPE tapes record the value that came out but not where it was evaluated** (`tune/bayesian-loop.ts:626`, `tune/tpe-loop.ts:265`). The points are in the state and the result, not on a path.                                                        |
| computed, not exposed | BO next point, batch, incumbent location, surrogate hyperparameters. TPE good and bad densities, candidates and scores (`tune/tpe-loop.ts:54`): kept in every state, none on a path. CMA-ES sampler covariance inside a study.                                  |
| missing               | BOHB, population-based training, multi-fidelity BO, random-forest surrogate, constrained BO, local-penalisation batches, knowledge gradient, a multi-objective BO loop (the two-objective expected hypervolume improvement exists, `tune/acquisitions.ts:268`). |

### 1.7 Graph algorithms (`graph/`)

This is the strongest family: paths, flows, colouring, cliques, components, spanning trees, matching, growth, percolation,
spreading, opinion, influence, WL, VF2 and power iterations all show their working.

| status                | what                                                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Settled node, frontier, distances, predecessors, residual graph, augmenting path, cut, potentials, DFS stack and low-links, R/P/X sets, modularity and labels. |
| weak                  | Community detection shows labels and quality, not which node moved for what gain.                                                                              |
| computed, not exposed | Community hierarchy per level, CELF upper bounds (`graph/influence.ts:255`).                                                                                   |
| missing               | k-core, global minimum cut, general (blossom) matching, Infomap, Kernighan-Lin, travelling-salesman heuristics (these are algorithms, not observables).        |

### 1.8 Logic, rules, patterns (`logic/`, `rules/`, `patterns/`)

| status                | what                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | SAT decide, propagate, conflict, learn, restart, flip. SLD call, exit, redo, fail, cut, and a recorded tree. Datalog rounds, and the first derivation of each fact with a derivation tree (result, `logic/datalog.ts:281`). Resolution given and kept clauses and proof. ILP literal, clause, candidate events. Rule learners: each rule, coverage, precision, CORELS bound, and per prediction which rule matched (`query/rule`, `query/matches`). |
| weak                  | SLD messages carry no unifier. Production system reports each firing but builds no derivation tree for a conclusion (Datalog does). Covering shows the rule chosen, not the candidates it beat; RIPPER's step event is a kind and a line of text.                                                                                                                                                                                                   |
| computed, not exposed | CDCL reasons, trail and activities, so no implication graph (`logic/_cdcl.ts:26`, 30). The neural theorem prover takes the maximum over proofs and drops which proof won (`logic/neural-theorem-prover.ts:300`).                                                                                                                                                                                                                                    |
| missing               | Any explanation of a **no**: unsatisfiable core, refutation trace for SAT, the deepest failed goal.                                                                                                                                                                                                                                                                                                                                                 |

### 1.9 Symbolic (`symbolic/`)

| status                | what                                                                                                                                                                                                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present               | Every operation has a `...Steps` form returning the rules applied: diff, integrate, series, limit, solve, simplify, expand, rewrite, implicit diff, and `stepsToLatex`.                                                                                          |
| weak                  | These are return values, not runs: no tape, channels or stepping.                                                                                                                                                                                                |
| computed, not exposed | Rules and substitutions tried and rejected (`symbolic/integrate.ts:148`, `attempt` in `_budget.ts:110`).**Whether the work budget cut the answer short**: `simplify` returns the best form so far with no mark (`_budget.ts:71`, `simplify.ts:339`). Work spent. |

### 1.10 Information (`information/`)

| status  | what                                                                                                                                                                                                                                      |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| present | Blahut-Arimoto bounds and gap, rate-distortion, bottleneck encoder and curve, MDL code lengths, arithmetic and range coding intervals, Huffman merges, LZ parses, Viterbi metrics, BP posteriors, Reed-Solomon decoding, SPRT in `stats`. |
| weak    | Belief propagation shows posteriors, not messages (`information/ldpc.ts:161`).                                                                                                                                                            |
| missing | Stepped forms for block codes, deflate, BWT; nothing needed for the single-pass measures.                                                                                                                                                 |

### 1.11 Worlds and environments

| status  | what                                                                                                                                    |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| present | Maze and cave generation as runs; a tagged registry of environments; some carry truth (model, shortest path before and after a change). |
| weak    | Environment `info` never reaches a tape.                                                                                                |
| missing | A common way to ask an environment for its optimal return.                                                                              |

## 2. Old plan items

| item (source)                                                                                                                                         | status             | evidence                                                  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ | --------------------------------------------------------- |
| Capture decisions and candidates not taken (docs/methods.md section 0)                                                                                | partly             | scores yes; action, dropped candidates no (1.2, 1.8, 1.9) |
| Record replay-buffer draws (methods.md, data-flow row)                                                                                                | not done           | `agents/value-based.ts:385`                               |
| Exact replay, seek and fork (methods.md)                                                                                                              | done               | `trace/session.ts:243`, `rl/training.ts:509`              |
| Agent probes: policy, greedy rollout (methods.md 4.3)                                                                                                 | partly             | agent method only                                         |
| Fixed-state Q values, `training/qFixed` (catalogue, RL)                                                                                               | not done           | no `fixedStates`; composable from checkpoints and `query` |
| Value iteration: greedy policy, changed count, backup of one state (catalogue)                                                                        | partly             | `V`, `delta`; `changed` only in policy iteration          |
| Policy gradient: entropy, KL, clip, explained variance / grad norm                                                                                    | done / not done    | `agents/_on-policy-agent.ts`                              |
| Model-based: step error, epistemic, aleatoric, imagined against true rollout                                                                          | not done           | 1.2                                                       |
| Off-policy evaluation: weight ESS and max weight                                                                                                      | not done           | 1.1                                                       |
| Bandit regret bound on the tape                                                                                                                       | partly             | `laiRobbinsBound` (`rl/bandits.ts:258`), not a channel    |
| Contextual bandit covariance and ellipsoid                                                                                                            | not done           | only `learn/theta`                                        |
| Search: tree as a record; reexpansions; MCTS rootValue and visits                                                                                     | partly             | 1.4                                                       |
| Genetic: diversity, population, best individual; QD archive board                                                                                     | not done           | 1.5                                                       |
| Games: per-support records, node-per-step backward induction                                                                                          | not done           | 1.3                                                       |
| SAT implication graph; PLP proof tree; explanation tree for a production conclusion                                                                   | not done           | 1.8                                                       |
| Catalogue TODOs: 19-state walk, blocking and shortcut mazes, off-policy MC control, tile coding, stepped arithmetic coder, sliding and discounted UCB | done (stale TODOs) | present in the library                                    |
| Stepped versions of function-only algorithms (algorithm-gaps.md GR, GA, AG, IN, LO)                                                                   | done               | its own Status section, spot-checked                      |
| algorithm-gaps.md absences: population-based training, global min cut, Gittins                                                                        | not done           | searched                                                  |
| Site ST-1 ILP traces (per-resolution events)                                                                                                          | partly             | ml-concepts/docs/omai-open-items.md                       |
| Site ST-2 rule learner sub-steps (grow, prune, beam)                                                                                                  | partly             | same                                                      |
| Site ST-3 Bayesian optimisation with posterior                                                                                                        | partly             | posterior done; forests, constraints, multi-fidelity not  |
| Site ST-6 TPE, BOHB, PBT, schedules                                                                                                                   | partly             | TPE and simulator done; BOHB, PBT not                     |
| Site ST-7 logic steps (unifiers, choices, Herbrand model)                                                                                             | partly             |                                                           |
| Site ST-9 CMA-ES population                                                                                                                           | done               | `optim/minimize/cmaes.ts` keeps it in state               |
| Site: optimistic multiplicative weights                                                                                                               | done               | `games/no-regret.ts:302`                                  |

## 3. New ideas no plan has

All are opt-in. None adds a required field or a rule for methods.
1. **First divergence of two runs.** `diffRuns` compares only configurations and end values (`trace/query.ts:327`). A function
   that walks two tapes and returns the first step and path where they differ answers "where did A* and greedy part" or
   "when did seed 3 go wrong". S.
2. **What if it had done otherwise.** Sessions already fork and can start from a given state (`trace/session.ts:177`, 243).
   Forcing one action at step t and replaying with the same keys measures how much that decision mattered. S to M.
3. **How settled was a decision.** Call `query` on the same state with many keys (stochastic agents and planners) and report
   how often each action wins. S, and it uses only what exists.
4. **Was it too little search.** At a past planning step, plan again with a larger budget and see whether the choice changes.
   A dear derived probe on MCTS, CEM, MPPI, beam. S to M.
5. **A truth gap for anything with a known answer**, tagged with the existing quantity `gap`: value error against `V*` for
   tabular environments, path cost against A*, regret against the bound, exploitability (already there). Separates "wrong"
   from "slow". M.
6. **Compare methods at equal work.** Tag expansions, pulls, environment steps and fitness evaluations with the existing
   `evaluations` quantity. S, tags only.
7. **The road not taken, as a habit for the few places where it is cheap**: TRPO trials, winning proof branch, symbolic
   rejected rules, sampled batch. S each.

## 4. Top five

| rank | what                                                                                                                                                                                                                                             | lets someone find out                                                                                                        | size                                                                         |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| 1    | Record the decision itself, off by default: action (and state or observation) on the training tape; the evaluated point or configuration in BO and TPE                                                                                           | What the agent did when its TD error or value jumped; which actions and states it actually tried; where the optimiser looked | S: the transition is already built in `rl/training.ts`; two channels in tune |
| 2    | A ready agent method (or session) for any observable agent, so no one has to write `defineAgentMethod` to get probes, `agentAt` and `fork`; fold `stats` into the channels while there                                                           | What the agent at step 4000 would do here; a greedy episode from any point; one name per number                              | S to M                                                                       |
| 3    | Turn state the solver already holds into channels: MCTS root visits and values, MAP-Elites archive, GA population, CFR current strategy, alpha vectors, CSP domains, principal variation, CEM mean and std, BO surrogate settings, TPE densities | Why a search is stuck, what it currently believes, where diversity went                                                      | M: about ten files, a few lines each                                         |
| 4    | First-divergence and what-if (ideas 1 and 2)                                                                                                                                                                                                     | Which decision made the difference between two runs, and how much it was worth                                               | S for divergence, M with forced actions                                      |
| 5    | Explain a no and a cut-off: a budget flag on symbolic results, CDCL reasons and an unsatisfiable core, the winning or deepest failed proof                                                                                                       | Why there is no answer, and whether an answer is complete                                                                    | S for the flag, M to L for cores                                             |

## 5. Limits of this reading

- Static only. Channel lists were extracted from the source and the claims in sections 1 and 4 spot-checked; the extraction
  missed tables built inline (one wrong claim was found and removed), so treat an unchecked "not exposed" with that in mind.
- Visualisation, records and the gallery were not looked at.
- The off-policy, safe and shield agents, strips planners and partial-order planning were read lightly.
