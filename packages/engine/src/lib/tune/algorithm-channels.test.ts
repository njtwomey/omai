import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { real } from '../space/index.ts'
import { bayesianOptimisationChannels } from './bayesian-loop.ts'
import { bohbChannels } from './bohb.ts'
import * as tune from './index.ts'
import { multiFidelityBayesianOptimisationChannels } from './multi-fidelity-loop.ts'
import { pbtChannels } from './population.ts'
import { greedyPortfolioChannels } from './portfolio.ts'
import { simulateScheduleChannels } from './simulation.ts'
import { tpeChannels } from './tpe-loop.ts'
import { studyChannels } from './tuning.ts'

const square = (x: unknown): number => (x as number) ** 2
const parabola = () => tune.functionObjective(square)
const interval = () => real(-1, 1)
const study = (options: tune.TuneOptions = {}) =>
  tune.studyAlgorithm(parabola(), interval(), { sampler: tune.gridSampler({ points: 5 }), ...options })
const box = { lo: [-1], hi: [1] }
const height = (x: readonly number[]): number => (x[0] ?? 0) ** 2
const loop = (options: tune.BayesianOptimisationOptions = {}) =>
  tune.bayesianOptimisationAlgorithm(height, box, { grid: 9, maxIterations: 5, ...options })
const bothFidelities = () =>
  tune.multiFidelityBayesianOptimisationAlgorithm(
    (x, fidelity) => (x[0] ?? 0) ** 2 + (fidelity === 'low' ? 0.1 : 0),
    box,
    {
      grid: 9,
      maxIterations: 10,
      init: { low: 4, high: 2 },
    },
  )
const boundedLoss = (x: unknown, budget: number): number => (x as number) ** 2 + 1 / budget
const bohb = (options: tune.BohbOptions = {}) =>
  tune.bohbAlgorithm(boundedLoss, interval(), tune.hyperbandSchedule({ maxResource: 9 }), { minPoints: 2, ...options })
const halvings = () =>
  tune.successiveHalvingSchedule({ nConfigs: 4, minResource: 1, maxResource: 4, reductionFactor: 2 })
const curves = (config: number, budget: number): number => 1 / (budget * (config + 1))
const losses = [
  [0.3, 0.9, 0.5],
  [0.8, 0.2, 0.6],
  [0.4, 0.4, 0.4],
]

const population = (options: tune.PbtOptions = {}) =>
  tune.populationBasedTrainingAlgorithm(tune.pbtToyProblem(), { readyInterval: 2, ...options })

describeAlgorithmChannels([
  algorithmRow(() => loop(), bayesianOptimisationChannels, 4, [
    () => loop({ acquisition: 'ucb' }),
    () => loop({ constraints: [(x) => -(x[0] ?? 0)], interleaveRandom: 2 }),
  ]),
  algorithmRow(() => bothFidelities(), multiFidelityBayesianOptimisationChannels, 3),
  algorithmRow(() => population(), pbtChannels, 6),
  algorithmRow(() => bohb(), bohbChannels, 40),
  algorithmRow(
    () => tune.simulateSchedule(curves, halvings(), { workers: 2, maxConfigs: 4 }),
    simulateScheduleChannels,
    40,
  ),
  algorithmRow(() => tune.greedyPortfolioAlgorithm(losses, { size: 3 }), greedyPortfolioChannels, 4),
  algorithmRow(() => tune.tpeAlgorithm(square, interval(), { nStartupTrials: 3, resolution: 11 }), tpeChannels, 6),
  algorithmRow(() => study(), studyChannels, 8),
])
