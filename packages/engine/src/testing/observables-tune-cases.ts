/**
 * The table of the observability test of tune: the study and the model-based loops (with a forest, with constraints and with two fidelities) as stepped algorithms, the
 * simulated multi-fidelity schedule, the four search estimators and the one-call `tune`. The objectives are a parabola
 * on one variable, the estimator a constant regressor, and the failures objectives that are not numbers. Not part of the
 * public API: `lib/tune/observables.test.ts` reads it, with the exemptions beside it.
 */

import { defineEstimator, NOTHING_TO_OBSERVE } from '../lib/estimator/index.ts'
import { meanSquaredError } from '../lib/metrics/index.ts'
import { choice, real } from '../lib/space/index.ts'
import { arange, asTensor, full, reshape, toArray, toFlat } from '../lib/tensor/index.ts'
import {
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'
import * as tune from '../lib/tune/index.ts'

const square = (x: unknown): number => (x as number) ** 2
const parabola = () => tune.functionObjective(square)
const nothing = () => tune.functionObjective(() => Number.NaN)
const interval = () => real(-1, 1)
// The grid runs out before the budget does, so the study says why it stopped.
const study = (options: tune.TuneOptions = {}) =>
  tune.studyAlgorithm(parabola(), interval(), { sampler: tune.gridSampler({ points: 5 }), ...options })

const box = { lo: [-1], hi: [1] }
const height = (x: readonly number[]): number => (x[0] ?? 0) ** 2
const lostHeight = (): number => Number.NaN
const loop = (options: tune.BayesianOptimisationOptions = {}) =>
  tune.bayesianOptimisationAlgorithm(height, box, { grid: 9, maxIterations: 5, ...options })

const bothFidelities = (x: readonly number[], fidelity: 'low' | 'high'): number =>
  (x[0] ?? 0) ** 2 + (fidelity === 'low' ? 0.1 : 0)
const multiFidelityLoop = () =>
  tune.multiFidelityBayesianOptimisationAlgorithm(bothFidelities, box, {
    grid: 9,
    maxIterations: 10,
    init: { low: 4, high: 2 },
  })

const population = (options: tune.PbtOptions = {}) =>
  tune.populationBasedTrainingAlgorithm(tune.pbtToyProblem(), { readyInterval: 2, ...options })
const nothingScored: tune.PbtProblem = { ...tune.pbtToyProblem(), score: () => Number.NaN }

const boundedLoss = (x: unknown, budget: number): number => square(x) + 1 / budget
const bohb = (options: tune.BohbOptions = {}) =>
  tune.bohbAlgorithm(boundedLoss, interval(), tune.hyperbandSchedule({ maxResource: 9 }), { minPoints: 2, ...options })

const halvings = () =>
  tune.successiveHalvingSchedule({ nConfigs: 4, minResource: 1, maxResource: 4, reductionFactor: 2 })
const curves = (config: number, budget: number): number => 1 / (budget * (config + 1))

// Three candidates on three tasks: the first two are specialists, the third is even.
const losses = [
  [0.3, 0.9, 0.5],
  [0.8, 0.2, 0.6],
  [0.4, 0.4, 0.4],
]

const rows = toArray(reshape(arange(12), [12, 1])) as number[][]
const data = { x: rows, y: toFlat(full([12], 2)) }
const constant = defineEstimator(
  {
    name: 'constant',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    fit: () => ({}),
    methods: (_, h) => ({ predict: (x) => full([asTensor(x).shape[0] ?? 0], h.c) }),
  },
  { c: 0 },
)
const scoring = { metric: meanSquaredError, cv: 2 }
const values = { c: [1, 2, 3, 4] }
const range = { c: choice([1, 2, 3, 4]) }

// A search descends nothing and has no stop test: it ends with its trials, its sampler or a lack of improvement.
const searching = { 'R3.stop': 'it ends with its trials, its sampler or a lack of improvement: no stop measure' }
const direct = 'a search is a direct estimator: fitting it runs its studies'
const sweeping = {
  'R3.objective': 'it reports one score per candidate, a step each: no iterate to take the value of',
  'R3.stop': 'it fits every candidate: there is no stop test',
}

const algorithms: ObservableCase[] = [
  solverCase('studyAlgorithm', () => study(), {
    steps: 8,
    skip: searching,
    failure: failureFixture(() => tune.studyAlgorithm(nothing(), interval(), { maxFailures: 2 })),
  }),
  solverCase('studyAlgorithm:patience', () => study({ sampler: tune.randomSampler(), patience: 2 }), {
    randomSteps: true,
    steps: 40,
    skip: searching,
  }),
  solverCase('tpeAlgorithm', () => tune.tpeAlgorithm(square, interval(), { nStartupTrials: 3, resolution: 11 }), {
    randomSteps: true,
    steps: 6,
    skip: searching,
    failure: failureFixture(() => tune.tpeAlgorithm(() => Number.NaN, interval(), { resolution: 11 })),
  }),
  solverCase('bayesianOptimisationAlgorithm', () => loop(), {
    startOnly: true,
    steps: 4,
    skip: searching,
    failure: failureFixture(() => tune.bayesianOptimisationAlgorithm(lostHeight, box, { grid: 9 })),
  }),
  solverCase('bayesianOptimisationAlgorithm:ucb', () => loop({ acquisition: 'ucb' }), {
    startOnly: true,
    steps: 4,
    skip: searching,
  }),
  solverCase('bayesianOptimisationAlgorithm:forest', () => loop({ surrogate: 'forest' }), {
    randomSteps: true,
    steps: 5,
    skip: searching,
  }),
  solverCase(
    'bayesianOptimisationAlgorithm:constraints',
    () => loop({ constraints: [(x) => 0.5 - (x[0] ?? 0)], interleaveRandom: 2 }),
    { randomSteps: true, steps: 4, skip: searching },
  ),
  solverCase('multiFidelityBayesianOptimisationAlgorithm', multiFidelityLoop, {
    startOnly: true,
    steps: 3,
    skip: searching,
    failure: failureFixture(() => tune.multiFidelityBayesianOptimisationAlgorithm(lostHeight, box, { grid: 9 })),
  }),
  solverCase('populationBasedTrainingAlgorithm', () => population(), {
    randomSteps: true,
    steps: 6,
    skip: searching,
    failure: failureFixture(() => tune.populationBasedTrainingAlgorithm(nothingScored)),
  }),
  solverCase(
    'populationBasedTrainingAlgorithm:tournament',
    () => population({ exploit: 'tournament', explore: 'resample', population: 4 }),
    { randomSteps: true, steps: 6, skip: searching },
  ),
  solverCase('bohbAlgorithm', () => bohb(), {
    randomSteps: true,
    steps: 40,
    skip: searching,
    failure: failureFixture(() =>
      tune.bohbAlgorithm(() => Number.NaN, interval(), tune.successiveHalvingSchedule({ nConfigs: 2, maxResource: 2 })),
    ),
  }),
  solverCase('greedyPortfolioAlgorithm', () => tune.greedyPortfolioAlgorithm(losses, { size: 3 }), {
    steps: 4,
    skip: { 'R3.stop': 'it adds a fixed number of members: there is no tolerance to meet' },
  }),
  simulationCase('simulateSchedule', () => tune.simulateSchedule(curves, halvings(), { workers: 2, maxConfigs: 4 }), {
    steps: 40,
  }),
]

const searches: ObservableCase[] = [
  estimatorCase('gridSearchCv', () => tune.gridSearchCv(constant, values, scoring), data, {
    plain: direct,
    skip: sweeping,
  }),
  estimatorCase('randomizedSearchCv', () => tune.randomizedSearchCv(constant, range, { ...scoring, nIter: 3 }), data, {
    plain: direct,
    skip: sweeping,
  }),
  estimatorCase('halvingGridSearchCv', () => tune.halvingGridSearchCv(constant, values, scoring), data, {
    plain: direct,
    skip: sweeping,
  }),
  estimatorCase('halvingRandomSearchCv', () => tune.halvingRandomSearchCv(constant, range, scoring), data, {
    plain: direct,
    skip: sweeping,
  }),
]

const calls: ObservableCase[] = [
  pathCase('tune', (tracer, policy) =>
    tune.tune(parabola(), interval(), { sampler: tune.gridSampler({ points: 5 }), nTrials: 8, tracer, policy }),
  ),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = [...algorithms, ...searches, ...calls]

/** Exports with no case, and why: none of tune's indexed methods is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
