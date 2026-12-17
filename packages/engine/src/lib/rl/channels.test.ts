import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { cartPole, pendulum } from '../environments/index.ts'
import { primalDualPolicyGradientChannels } from './constrained.ts'
import { gittinsChannels } from './gittins.ts'
import * as rl from './index.ts'
import {
  modifiedPolicyIterationChannels,
  policyEvaluationChannels,
  policyIterationChannels,
  valueIterationChannels,
} from './mdp.ts'
import { fittedQEvaluationChannels, fittedQIterationChannels, tabularFqeChannels } from './off-policy.ts'
import { cemPlannerChannels, mctsChannels, rolloutPlannerChannels } from './planning.ts'
import { pointBasedValueIterationChannels, pomdpValueIterationChannels } from './pomdp.ts'
import { rolloutChannels } from './rollout.ts'
import { trainingChannels } from './training.ts'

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
const transition = (observation: number, action: number, reward: number, next: number, terminated = false) => ({
  observation,
  action,
  reward,
  nextObservation: next,
  terminated,
  truncated: false,
})
const logged = [transition(0, 0, 0, 1), transition(1, 1, 1, 2, true), transition(0, 1, 0, 1), transition(1, 0, 0, 0)]
const target = [1, 1, 0]
const tabular = { nStates: 3, nActions: 2, initial: [1, 0, 0] }
const features = (o: number, a: number): number[] => [o, a]
const lookup = () => (inputs: readonly (readonly number[])[], targets: readonly number[]) => {
  const table = new Map(inputs.map((x, i) => [x.join(), targets[i] ?? 0]))
  return (xs: readonly (readonly number[])[]): number[] => xs.map((x) => table.get(x.join()) ?? 0)
}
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
const push = (): number => 1
const trained = { episodes: 2, evalEvery: 1, evalEpisodes: 1 }

describeAlgorithmChannels([
  algorithmRow(
    () => rl.primalDualPolicyGradientAlgorithm(mdp, cost, { limit: 0.5, policyRate: 0.5, dualRate: 0.5 }),
    primalDualPolicyGradientChannels,
    30,
  ),
  algorithmRow(() => rl.gittinsAlgorithm(1, 1, { tol: 1e-3 }), gittinsChannels, 20),
  algorithmRow(() => rl.valueIterationAlgorithm(mdp), valueIterationChannels, 30),
  algorithmRow(() => rl.policyEvaluationAlgorithm(mdp, target), policyEvaluationChannels, 30),
  algorithmRow(() => rl.policyIterationAlgorithm(mdp), policyIterationChannels, 30),
  algorithmRow(() => rl.modifiedPolicyIterationAlgorithm(mdp, { m: 2 }), modifiedPolicyIterationChannels, 30),
  algorithmRow(() => rl.tabularFqeAlgorithm(logged, target, tabular), tabularFqeChannels, 30),
  algorithmRow(() => rl.fittedQEvaluationAlgorithm(logged, targetPolicy, fqe), fittedQEvaluationChannels, 30),
  algorithmRow(() => rl.fittedQIterationAlgorithm(logged, fqe), fittedQIterationChannels, 30),
  algorithmRow(() => rl.mctsAlgorithm(cartPole.create(), balanced, { depth: 5 }), mctsChannels, 30),
  algorithmRow(
    () => rl.rolloutPlannerAlgorithm(cartPole.create(), balanced, { rollouts: 4, horizon: 8 }),
    rolloutPlannerChannels,
    30,
  ),
  algorithmRow(() => rl.cemPlannerAlgorithm(swing(), [1, 0], { horizon: 3, population: 8 }), cemPlannerChannels, 4),
  algorithmRow(() => rl.pomdpValueIterationAlgorithm(tigerPomdp()), pomdpValueIterationChannels, 3),
  algorithmRow(() => rl.pointBasedValueIterationAlgorithm(tigerPomdp(), beliefs), pointBasedValueIterationChannels, 30),
  algorithmRow(() => rl.rolloutAlgorithm(cart(), push), rolloutChannels, 40),
  algorithmRow(() => rl.trainingAlgorithm(cart(), policyAgent(push), trained), trainingChannels, 60),
])
