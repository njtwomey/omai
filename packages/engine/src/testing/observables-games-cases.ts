/**
 * The table of the observability test of games: one row per indexed algorithm, one for each of the two exported
 * algorithms without a tag (CFR and Lemke-Howson), and one for each function that runs one of them in a single call. The
 * games are 2 x 2 and 3 x 3 matrix games, the glove game and Kuhn poker; the failures are the same games with a payoff
 * that is not a number. Not part of the public API: `lib/games/observables.test.ts` reads it, with the exemptions beside
 * it.
 */

import * as games from '../lib/games/index.ts'
import {
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const pennies = () => games.matchingPennies()
const dilemma = () => games.prisonersDilemma()
const rps = () => games.rockPaperScissors()
const unpriced = () =>
  games.bimatrixGame(
    [
      [Number.NaN, 0],
      [0, 1],
    ],
    [
      [1, 0],
      [0, 1],
    ],
  )
const hawk = [
  [-1, 2],
  [0, 1],
]
const lost = [
  [Number.NaN, 0],
  [0, 1],
]
const times = { timepoints: [0, 0.5, 1, 1.5, 2] }
const left = { x0: [0.9, 0.1] }

const kuhn = () => games.kuhnPoker()
function unpaid(): ReturnType<typeof games.kuhnPoker> {
  const game = games.kuhnPoker()
  return { ...game, returns: (s) => game.returns(s).map(() => Number.NaN) }
}

const glove = games.gloveGame(1, 2)

const noObjective = 'it has no objective, and its NashConv is a gap to equilibrium, which has no quantity (README 2.8)'
const finite = 'a finite procedure: it has no objective and no measure of the distance to its end'

export const cases: readonly ObservableCase[] = [
  simulationCase('replicatorDynamicsAlgorithm', () => games.replicatorDynamicsAlgorithm(hawk, { ...times, ...left }), {
    failure: failureFixture(() => games.replicatorDynamicsAlgorithm(lost, times)),
  }),
  simulationCase(
    'asymmetricReplicatorDynamicsAlgorithm',
    () => games.asymmetricReplicatorDynamicsAlgorithm(dilemma(), times),
    { failure: failureFixture(() => games.asymmetricReplicatorDynamicsAlgorithm(unpriced(), times)) },
  ),
  simulationCase('projectedReplicatorDynamicsAlgorithm', () => games.projectedReplicatorDynamicsAlgorithm(rps()), {
    failure: failureFixture(() => games.projectedReplicatorDynamicsAlgorithm(unpriced())),
  }),
  simulationCase('sampledShapleyAlgorithm', () => games.sampledShapleyAlgorithm(3, glove, { samples: 20 }), {
    failure: failureFixture(() => games.sampledShapleyAlgorithm(3, () => Number.NaN, { samples: 20 })),
  }),
  onlineCase('fictitiousPlayAlgorithm', () => games.fictitiousPlayAlgorithm(rps()), {
    failure: failureFixture(() => games.fictitiousPlayAlgorithm(unpriced())),
  }),
  onlineCase('stochasticFictitiousPlayAlgorithm', () => games.stochasticFictitiousPlayAlgorithm(rps()), {
    failure: failureFixture(() => games.stochasticFictitiousPlayAlgorithm(unpriced())),
  }),
  onlineCase('bestResponseDynamicsAlgorithm', () => games.bestResponseDynamicsAlgorithm(dilemma()), {
    failure: failureFixture(() => games.bestResponseDynamicsAlgorithm(unpriced())),
  }),
  onlineCase('regretMatchingAlgorithm', () => games.regretMatchingAlgorithm(pennies()), {
    failure: failureFixture(() => games.regretMatchingAlgorithm(unpriced())),
  }),
  onlineCase('multiplicativeWeightsAlgorithm', () => games.multiplicativeWeightsAlgorithm(pennies()), {
    failure: failureFixture(() => games.multiplicativeWeightsAlgorithm(unpriced())),
  }),
  solverCase('psroAlgorithm', () => games.psroAlgorithm(rps()), {
    skip: { 'R3.objective': noObjective, 'R3.stop': 'it stops when the oracle finds no new strategy, a yes or no' },
    failure: failureFixture(() => games.psroAlgorithm(unpriced(), { metaSolver: 'uniform' })),
  }),
  onlineCase('mccfrAlgorithm', () => games.mccfrAlgorithm(kuhn()), {
    failure: failureFixture(() => games.mccfrAlgorithm(unpaid())),
  }),
  onlineCase('cfrAlgorithm', () => games.cfrAlgorithm(kuhn()), {
    failure: failureFixture(() => games.cfrAlgorithm(unpaid())),
  }),
  solverCase('iteratedEliminationAlgorithm', () => games.iteratedEliminationAlgorithm(dilemma()), {
    skip: { 'R3.objective': finite, 'R3.stop': finite },
    failure: failureFixture(() => games.iteratedEliminationAlgorithm(unpriced())),
  }),
  solverCase('lemkeHowsonAlgorithm', () => games.lemkeHowsonAlgorithm(pennies()), {
    skip: { 'R3.objective': finite, 'R3.stop': finite },
    failure: failureFixture(() => games.lemkeHowsonAlgorithm(unpriced())),
  }),

  pathCase('replicatorDynamics', (tracer, policy) => games.replicatorDynamics(hawk, { ...times, tracer, policy })),
  pathCase('asymmetricReplicatorDynamics', (tracer, policy) =>
    games.asymmetricReplicatorDynamics(dilemma(), { ...times, tracer, policy }),
  ),
  pathCase('projectedReplicatorDynamics', (tracer, policy) =>
    games.projectedReplicatorDynamics(rps(), { iterations: 5, tracer, policy }),
  ),
  pathCase('sampledShapley', (tracer, policy) => games.sampledShapley(3, glove, { samples: 5, tracer, policy })),
  pathCase('fictitiousPlay', (tracer, policy) => games.fictitiousPlay(rps(), { iterations: 5, tracer, policy })),
  pathCase('stochasticFictitiousPlay', (tracer, policy) =>
    games.stochasticFictitiousPlay(rps(), { iterations: 5, tracer, policy }),
  ),
  pathCase('bestResponseDynamics', (tracer, policy) => games.bestResponseDynamics(dilemma(), { tracer, policy })),
  pathCase('regretMatching', (tracer, policy) => games.regretMatching(pennies(), { iterations: 5, tracer, policy })),
  pathCase('multiplicativeWeights', (tracer, policy) =>
    games.multiplicativeWeights(pennies(), { iterations: 5, tracer, policy }),
  ),
  pathCase('psro', (tracer, policy) => games.psro(rps(), { tracer, policy })),
  pathCase('mccfr', (tracer, policy) => games.mccfr(kuhn(), { iterations: 5, tracer, policy })),
  pathCase('cfr', (tracer, policy) => games.cfr(kuhn(), { iterations: 5, tracer, policy })),
  pathCase('iteratedElimination', (tracer, policy) => games.iteratedElimination(dilemma(), { tracer, policy })),
  pathCase('lemkeHowson', (tracer, policy) => games.lemkeHowson(pennies(), { tracer, policy })),
]

export const notCovered: Readonly<Record<string, string>> = {}
