/**
 * The table of the observability test of rl: one row per algorithm (the domain has no estimators) and one for each
 * function that runs one of them in a single call. The problems are a three state MDP, the tiger POMDP, four logged
 * transitions and a short cart-pole or pendulum episode. Not part of the public API: `lib/rl/observables.test.ts` reads
 * it, with the exemptions beside it.
 */

import { cartPole, pendulum } from '../lib/environments/index.ts'
import { key } from '../lib/random/index.ts'
import * as rl from '../lib/rl/index.ts'
import {
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const { make, policyAgent, pomdp, tabularMdp, tigerPomdp } = rl

const mdp = tabularMdp({
  transitions: [
    [
      [0.5, 0.5, 0],
      [0, 1, 0],
    ],
    [
      [1, 0, 0],
      [0, 0, 1],
    ],
    [
      [0, 0, 1],
      [0, 0, 1],
    ],
  ],
  rewards: [
    [0, 0],
    [0, 1],
    [0, 0],
  ],
  terminalStates: [2],
  initial: [1, 0, 0],
  gamma: 0.9,
})
const cost = tabularMdp({
  transitions: [
    [
      [0.5, 0.5, 0],
      [0, 1, 0],
    ],
    [
      [1, 0, 0],
      [0, 0, 1],
    ],
    [
      [0, 0, 1],
      [0, 0, 1],
    ],
  ],
  rewards: [
    [1, 0],
    [0, 1],
    [0, 0],
  ],
  terminalStates: [2],
  initial: [1, 0, 0],
  gamma: 0.9,
})
// One state that pays a reward so large that the second backup overflows.
const huge = tabularMdp({ transitions: [[[1]]], rewards: [[1e308]], gamma: 0.9 })
const hugePomdp = pomdp({ transitions: [[[1]]], observations: [[[1]]], rewards: [[1e308]] })

const transition = (observation: number, action: number, reward: number, next: number, terminated = false) => ({
  observation,
  action,
  reward,
  nextObservation: next,
  terminated,
  truncated: false,
})
const logged = [transition(0, 0, 0, 1), transition(1, 1, 1, 2, true), transition(0, 1, 0, 1), transition(1, 0, 0, 0)]
const overflowing = [transition(0, 0, 1e308, 0)]
const target = [1, 1, 0]
const tabular = { nStates: 3, nActions: 2, initial: [1, 0, 0] }

const features = (o: number, a: number): number[] => [o, a]
// A regression that looks its targets up: what a tabular fit of the action values is.
const lookup = () => (inputs: readonly (readonly number[])[], targets: readonly number[]) => {
  const table = new Map(inputs.map((x, i) => [x.join(), targets[i] ?? 0]))
  return (xs: readonly (readonly number[])[]): number[] => xs.map((x) => table.get(x.join()) ?? 0)
}
const broken = () => () => (xs: readonly (readonly number[])[]) => xs.map(() => Number.NaN)
const fqe = { nActions: 2, features, fit: lookup(), initialObservations: [0] }
const targetPolicy = (): number[] => [0.5, 0.5]

const beliefs = [
  [0.5, 0.5],
  [0.9, 0.1],
  [0.1, 0.9],
]

const cart = () => make(cartPole)
const swing = () => pendulum.create()
const balanced = [0, 0, 0.1, 0] as const
// The same environment with a reward that is not a number.
function unrewarded<S, O, A>(env: rl.Env<S, O, A>): rl.Env<S, O, A> {
  return { ...env, step: (s, a, k) => ({ ...env.step(s, a, k), reward: Number.NaN }) }
}
const push = (): number => 1
const trained = { episodes: 2, evalEvery: 1, evalEpisodes: 1 }

const fixedPoint = 'a fixed-point iteration of a Bellman operator has no objective'
const fixedRounds = 'it runs the rounds it is given: it has no test of stationarity'
const ownPolicy =
  'its option `policy` is its own policy, so a caller cannot set the trace policy and tensors are not recorded'

export const cases: readonly ObservableCase[] = [
  solverCase('gittinsAlgorithm', () => rl.gittinsAlgorithm(1, 1, { tol: 1e-3 }), {
    skip: {
      'R3.objective': 'a bisection for a root has no objective',
      'R7.failure': 'its inputs are checked before it starts',
    },
    steps: 20,
  }),
  solverCase('gittinsIndicesAlgorithm', () => rl.gittinsIndicesAlgorithm([1, 2], [1, 1], { tol: 1e-3 }), {
    skip: {
      'R3.objective': 'a bisection for a root has no objective',
      'R7.failure': 'its inputs are checked before it starts',
    },
    steps: 20,
  }),
  solverCase('valueIterationAlgorithm', () => rl.valueIterationAlgorithm(mdp), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.valueIterationAlgorithm(huge)),
  }),
  solverCase('policyEvaluationAlgorithm', () => rl.policyEvaluationAlgorithm(mdp, target), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.policyEvaluationAlgorithm(huge, [0])),
  }),
  solverCase('policyIterationAlgorithm', () => rl.policyIterationAlgorithm(mdp), {
    failure: failureFixture(() => rl.policyIterationAlgorithm(huge)),
  }),
  solverCase('modifiedPolicyIterationAlgorithm', () => rl.modifiedPolicyIterationAlgorithm(mdp, { m: 2 }), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.modifiedPolicyIterationAlgorithm(huge, { m: 2 })),
  }),
  solverCase('tabularFqeAlgorithm', () => rl.tabularFqeAlgorithm(logged, target, tabular), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.tabularFqeAlgorithm(overflowing, [0], { nStates: 1, nActions: 1 })),
  }),
  solverCase('fittedQEvaluationAlgorithm', () => rl.fittedQEvaluationAlgorithm(logged, targetPolicy, fqe), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.fittedQEvaluationAlgorithm(logged, targetPolicy, { ...fqe, fit: broken() })),
  }),
  solverCase('fittedQIterationAlgorithm', () => rl.fittedQIterationAlgorithm(logged, fqe), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.fittedQIterationAlgorithm(logged, { ...fqe, fit: broken() })),
  }),
  solverCase('pointBasedValueIterationAlgorithm', () => rl.pointBasedValueIterationAlgorithm(tigerPomdp(), beliefs), {
    skip: { 'R3.objective': fixedPoint },
    failure: failureFixture(() => rl.pointBasedValueIterationAlgorithm(hugePomdp, [[1]])),
  }),
  // The finite horizon recursion runs to its horizon and tests nothing.
  simulationCase('pomdpValueIterationAlgorithm', () => rl.pomdpValueIterationAlgorithm(tigerPomdp()), {
    steps: 3,
    failure: failureFixture(() => rl.pomdpValueIterationAlgorithm(hugePomdp)),
  }),
  solverCase(
    'primalDualPolicyGradientAlgorithm',
    () => rl.primalDualPolicyGradientAlgorithm(mdp, cost, { limit: 0.5, policyRate: 0.5, dualRate: 0.5 }),
    {
      skip: { 'R3.stop': fixedRounds },
      failure: failureFixture(() =>
        rl.primalDualPolicyGradientAlgorithm(huge, huge, { limit: 0.5, policyRate: 0.5, dualRate: 0.5 }),
      ),
    },
  ),
  solverCase('cemPlannerAlgorithm', () => rl.cemPlannerAlgorithm(swing(), [1, 0], { horizon: 3, population: 8 }), {
    randomSteps: true,
    steps: 4,
    skip: { 'R3.stop': fixedRounds },
    failure: failureFixture(() => rl.cemPlannerAlgorithm(unrewarded(swing()), [1, 0], { horizon: 3, population: 8 })),
  }),
  simulationCase('rolloutAlgorithm', () => rl.rolloutAlgorithm(cart(), push), {
    startOnly: true,
    steps: 40,
    failure: failureFixture(() => rl.rolloutAlgorithm(unrewarded(cart()), push)),
  }),
  simulationCase(
    'rolloutPlannerAlgorithm',
    () => rl.rolloutPlannerAlgorithm(cartPole.create(), balanced, { rollouts: 4, horizon: 8 }),
    {
      failure: failureFixture(() =>
        rl.rolloutPlannerAlgorithm(unrewarded(cartPole.create()), balanced, { rollouts: 4, horizon: 8 }),
      ),
    },
  ),
  simulationCase('mctsAlgorithm', () => rl.mctsAlgorithm(cartPole.create(), balanced, { depth: 5 }), {
    failure: failureFixture(() => rl.mctsAlgorithm(unrewarded(cartPole.create()), balanced, { depth: 5 })),
  }),
  simulationCase('treeSearch', () => rl.treeSearch(rl.envSimulator(cartPole.create()), balanced, { depth: 5 }), {
    failure: failureFixture(() =>
      rl.treeSearch(rl.envSimulator(unrewarded(cartPole.create())), balanced, { depth: 5 }),
    ),
  }),
  onlineCase('trainingAlgorithm', () => rl.trainingAlgorithm(cart(), policyAgent(push), trained), {
    startOnly: true,
    steps: 60,
    failure: failureFixture(() => rl.trainingAlgorithm(unrewarded(cart()), policyAgent(push), trained)),
  }),

  pathCase('valueIteration', (tracer, policy) => rl.valueIteration(mdp, { tracer, policy })),
  pathCase('policyEvaluation', (tracer, policy) =>
    rl.policyEvaluation(mdp, target, { method: 'iterative', tracer, policy }),
  ),
  pathCase('policyIteration', (tracer) => rl.policyIteration(mdp, { tracer }), {
    skip: { 'R1.never-emitted': ownPolicy },
  }),
  pathCase('pomdpValueIteration', (tracer, policy) => rl.pomdpValueIteration(tigerPomdp(), 3, { tracer, policy })),
  pathCase('pointBasedValueIteration', (tracer, policy) =>
    rl.pointBasedValueIteration(tigerPomdp(), beliefs, { iterations: 5, tracer, policy }),
  ),
  pathCase('tabularFqe', (tracer, policy) => rl.tabularFqe(logged, target, { ...tabular, tracer, policy })),
  pathCase('fittedQIteration', (tracer, policy) =>
    rl.fittedQIteration(logged, { ...fqe, maxIterations: 5, tracer, policy }),
  ),
  pathCase('fittedQEvaluation', (tracer, policy) =>
    rl.fittedQEvaluation(logged, targetPolicy, { ...fqe, maxIterations: 5, tracer, policy }),
  ),
  pathCase('mcts', (tracer, policy) =>
    rl.mcts(cartPole.create(), balanced, { simulations: 5, depth: 5, tracer, policy }),
  ),
  pathCase(
    'rolloutPlanner',
    (tracer) => rl.rolloutPlanner(cartPole.create(), balanced, { rollouts: 3, horizon: 5, tracer }),
    { skip: { 'R1.never-emitted': ownPolicy } },
  ),
  pathCase('cem', (tracer, policy) =>
    rl.cem(swing(), [1, 0], { horizon: 3, population: 8, iterations: 3, tracer, policy }),
  ),
  pathCase('evaluatePolicy', (tracer, policy) =>
    rl.evaluatePolicy(cart(), push, { episodes: 2, key: key(0), tracer, policy }),
  ),
  pathCase('trainAgent', (tracer, policy) =>
    rl.trainAgent(cart(), policyAgent(push), { ...trained, seed: 0, tracer, policy }),
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
