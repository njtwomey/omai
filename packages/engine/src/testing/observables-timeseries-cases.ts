/**
 * The table of the observability test of timeseries: one row per indexed algorithm and estimator, one for each exported
 * algorithm without a tag (MSTL, the shapelet scan and the likelihood fits), and one for each function that runs one of
 * them in a single call. The series are sixty samples of a sine wave, a trend and noise; the failures are the same series
 * with a value that is not a number, or scaled until the sums overflow. Not part of the public API:
 * `lib/timeseries/observables.test.ts` reads it, with the exemptions beside it.
 */

import { filtering } from '../lib/dynamics/index.ts'
import { key, normal } from '../lib/random/index.ts'
import { completeOption } from '../lib/space/index.ts'
import { add, arange, mul, sin, stack, toArray, toFlat } from '../lib/tensor/index.ts'
import * as ts from '../lib/timeseries/index.ts'
import {
  estimatorCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const n = 60
const time = arange(n)
const wave = add(add(5, mul(0.02, time)), add(sin(mul(time, Math.PI / 6)), mul(0.3, normal(key(1), [n]))))
const partner = add(mul(0.8, wave), mul(0.2, normal(key(2), [n])))
const series = Array.from(toFlat(wave))
const pairs = toArray(stack([wave, partner], 1)) as number[][]
// Without the noise the two series satisfy an exact linear recurrence: the moment matrices are singular.
const smooth = add(add(5, mul(0.02, time)), add(sin(mul(time, Math.PI / 6)), mul(0.3, sin(mul(time, 1.7)))))
const noiseless = toArray(stack([smooth, add(mul(0.8, smooth), mul(0.2, sin(mul(time, 0.9))))], 1)) as number[][]
const channels = stack([wave, partner], 0)
const broken = series.map((v, i) => (i === 20 ? Number.NaN : v))
const huge = series.map((v) => v * 1e200)
// Finite values near the largest a double holds: the running sums of the smoothers overflow.
const nearLimit = series.map((v) => (v / Math.max(...series.map(Math.abs))) * 1.5e308)
const hugePairs = pairs.map((row) => row.map((v) => v * 1e200))
const stream = series.slice(40)
const history = series.slice(0, 40)

const step = [0, 0.1, -0.1, 0, 0.1, 5, 5.2, 4.9, 5.1, 5]
const bumps = [
  [0, 0, 1, 2, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 1, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
]
const classes = [1, 0, 1, 0]
const shapelets = { series: bumps, labels: classes, nClasses: 2 }
const overflowing = { ...shapelets, series: bumps.map((row) => row.map((v) => v * 1e200)) }

const ranging = () => filtering.stateSpaceModels.make({ kind: 'range' })
const walk = () => filtering.stateSpaceModels.make({ kind: 'random-walk' })

const ar1 = { order: [1, 0, 0] as const }
const holtWinters = { error: 'add', trend: 'add', seasonal: 'add', period: 12 } as const
const holt = { error: 'add', trend: 'add', seasonal: 'none' } as const
const smoothing = {
  alpha: 0.3,
  beta: 0.1,
  gamma: 0.1,
  level0: 5,
  trend0: 0,
  seasonal0: Array.from(toFlat(mul(0, arange(12)))),
}
const garch = { mu: 5, omega: 0.1, alpha: [0.1], gamma: [], beta: [0.8] }
const egarch = { kind: 'egarch' } as const

// The first fold of the default splitter has ten values: the season is shorter.
const rivals = { last: ts.seasonalNaive(), season: ts.seasonalNaive({ period: 4 }) }

const once = 'it reads each observation once: there is no distance to its end'
const passes = 'it makes a fixed number of smoothing passes: it has no objective and no distance to its end'
const scan = 'it scores every candidate once: it has no objective and no distance to its end'

export const cases: readonly ObservableCase[] = [
  estimatorCase(
    'bocpdDetector',
    () =>
      ts.bocpdDetector.with({
        model: { kind: 'mean', sigma: 0.5, priorMean: 0, priorStd: 5 },
        hazard: { kind: 'constant', rate: 0.1 },
      }),
    ts.changepointData(step),
    { kind: 'bayesian', skip: { 'R3.stop': once } },
  ),
  estimatorCase(
    'nonlinearFilter',
    () =>
      ts.nonlinearFilter.with({
        model: completeOption(filtering.stateSpaceModels, { kind: 'range' }),
        filter: completeOption(filtering.nonlinearFilters, { kind: 'unscented' }),
      }),
    ts.stateSpaceData(filtering.simulateStateSpace(ranging(), 6, key(0)).observations),
    { kind: 'bayesian', skip: { 'R3.stop': once } },
  ),
  estimatorCase(
    'particleFilter',
    () => ts.particleFilter.with({ particles: 50 }),
    ts.stateSpaceData(filtering.simulateStateSpace(walk(), 6, key(0)).observations),
    { randomSteps: true, kind: 'bayesian', skip: { 'R3.stop': once } },
  ),

  estimatorCase(
    'seasonalNaive',
    () => ts.seasonalNaive({ period: 12 }),
    { x: wave },
    {
      plain: 'the fit is one call that has no session: the tape is what the tracer it is given receives',
      skip: {
        'R4.end': 'a closed form: the one-call base writes its channel to fitted.run and nothing to the tracer (O-F04)',
      },
    },
  ),
  estimatorCase(
    'lagForecaster',
    () => ts.lagForecaster({ lags: [1, 12] }),
    { x: wave },
    {
      plain: 'the fit is one call that has no session: the tape is what the tracer it is given receives',
      skip: {
        'R4.end': 'a closed form: the one-call base writes its channel to fitted.run and nothing to the tracer (O-F04)',
      },
    },
  ),
  estimatorCase('etsForecaster', () => ts.etsForecaster(), { x: wave }),
  estimatorCase('arimaForecaster', () => ts.arimaForecaster({ order: [1, 0, 0] }), { x: wave }),
  estimatorCase(
    'autoArimaForecaster',
    () => ts.autoArimaForecaster({ maxP: 1, maxQ: 1 }),
    { x: wave },
    {
      skip: {
        'R3.stop': 'it fits candidate models until none next to the best is better: there is no distance to its end',
      },
    },
  ),
  estimatorCase(
    'autoEtsForecaster',
    () => ts.autoEtsForecaster(),
    { x: wave },
    {
      skip: { 'R3.stop': 'it fits every candidate once: there is no distance to its end' },
    },
  ),
  solverCase('autoArimaAlgorithm', () => ts.autoArimaAlgorithm(series, { maxP: 1, maxQ: 1 }), {
    skip: {
      'R3.stop': 'it fits candidate models until none next to the best is better: there is no distance to its end',
    },
  }),
  solverCase('autoEtsAlgorithm', () => ts.autoEtsAlgorithm(series), {
    skip: { 'R3.stop': 'it fits every candidate once: there is no distance to its end' },
  }),
  solverCase(
    'modelSearchAlgorithm',
    () =>
      ts.modelSearchAlgorithm<number, number>({
        name: 'walk',
        config: {},
        start: [0],
        label: String,
        fit: (k) => ({ fit: k, criterion: (k - 3) ** 2, logLikelihood: 0 }),
        neighbours: (k) => [k - 1, k + 1],
        maxModels: 20,
      }),
    { skip: { 'R3.stop': 'it walks until no neighbour is better: there is no distance to its end' } },
  ),
  estimatorCase('thetaForecaster', () => ts.thetaForecaster(), { x: wave }),
  estimatorCase('decomposableForecaster', () => ts.decomposableForecaster({ changepoints: 4 }), { x: wave }),
  solverCase('decomposableAlgorithm', () => ts.decomposableAlgorithm(series, { changepoints: 4 })),
  estimatorCase(
    'dtwNeighboursClassifier',
    () => ts.dtwNeighboursClassifier(),
    { x: bumps, y: classes },
    {
      plain: 'nothing to step through: it keeps the training series',
      skip: {
        'R3.objective': 'it keeps the training series: there is no objective',
        'R3.stop': 'it keeps the training series: there is no distance to its end',
        'R4.end': 'the one-call base writes its channels to fitted.run and nothing to the tracer (O-F04)',
      },
    },
  ),
  estimatorCase('dtwKMeans', () => ts.dtwKMeans({ nClusters: 2 }), { x: bumps }),
  estimatorCase(
    'rocket',
    () => ts.rocket({ nKernels: 5 }),
    { x: bumps },
    {
      plain: 'nothing to step through: the kernels are drawn once',
      skip: {
        'R3.objective': 'it draws random kernels: there is no objective',
        'R3.stop': 'it draws random kernels: there is no distance to its end',
        'R4.end': 'the one-call base writes its channels to fitted.run and nothing to the tracer (O-F04)',
      },
    },
  ),
  solverCase('dtwKMeansAlgorithm', () => ts.dtwKMeansAlgorithm(bumps, { nClusters: 2 })),
  solverCase('dtwBarycentreAlgorithm', () => ts.dtwBarycentreAlgorithm(bumps)),
  solverCase('softDtwBarycentreAlgorithm', () => ts.softDtwBarycentreAlgorithm(bumps)),
  estimatorCase(
    'crostonForecaster',
    () => ts.crostonForecaster(),
    { x: [0, 2, 0, 0, 3, 1, 0, 4, 0, 0, 2, 0] },
    {
      skip: {
        'R3.objective': 'it smooths the series once: it has no objective',
        'R3.stop': 'it reads each period once: there is no distance to its end',
      },
    },
  ),
  solverCase('intermittentAlgorithm', () => ts.intermittentAlgorithm([0, 2, 0, 0, 3, 1, 0, 4, 0, 0, 2, 0]), {
    skip: {
      'R3.objective': 'it smooths the series once: it has no objective',
      'R3.stop': 'it reads each period once: there is no distance to its end',
    },
  }),
  estimatorCase('markovSwitchingForecaster', () => ts.markovSwitchingForecaster({ order: 1 }), { x: wave }),
  solverCase('markovSwitchingAlgorithm', () => ts.markovSwitchingAlgorithm(series, { order: 1 })),
  estimatorCase('structuralForecaster', () => ts.structuralForecaster({ seasonal: 'dummy', period: 4 }), { x: wave }),

  solverCase('backtestAlgorithm', () => ts.backtestAlgorithm(rivals, series), {
    skip: {
      'R3.objective': 'it scores forecasters in turn: it has no objective',
      'R3.stop': 'it scores every fold: there is no distance to its end',
    },
  }),
  solverCase('arOrderAlgorithm', () => ts.arOrderAlgorithm(series, 4), {
    skip: { 'R3.stop': 'it tries every order: there is no distance to its end' },
    failure: failureFixture(() => ts.arOrderAlgorithm(huge, 4)),
  }),
  solverCase('cointegrationRankAlgorithm', () => ts.cointegrationRankAlgorithm(pairs), {
    skip: {
      'R3.objective': 'it tests ranks in turn: it has no objective',
      'R3.stop': 'it stops at the first test passed',
    },
    failure: failureFixture(() => ts.cointegrationRankAlgorithm(noiseless)),
  }),
  onlineCase('cusumAlgorithm', () => ts.cusumAlgorithm(series), {
    failure: failureFixture(() => ts.cusumAlgorithm(broken)),
  }),
  onlineCase('pageHinkleyAlgorithm', () => ts.pageHinkleyAlgorithm(series), {
    failure: failureFixture(() => ts.pageHinkleyAlgorithm(broken)),
  }),
  onlineCase('etsAlgorithm', () => ts.etsAlgorithm(series, holtWinters, smoothing), {
    failure: failureFixture(() => ts.etsAlgorithm(broken, holtWinters, smoothing)),
  }),
  onlineCase('flossAlgorithm', () => ts.flossAlgorithm(ts.stump(history, 8), history, 8, stream)),
  onlineCase('garchFilterAlgorithm', () => ts.garchFilterAlgorithm(series, { p: 1, q: 1 }, garch), {
    failure: failureFixture(() => ts.garchFilterAlgorithm(broken, { p: 1, q: 1 }, garch)),
  }),
  simulationCase('innovationsAlgorithm', () => ts.innovationsAlgorithm([1, 0.5, 0.25, 0.1]), {
    failure: failureFixture(() => ts.innovationsAlgorithm([1, Number.NaN, 0.25, 0.1])),
  }),
  solverCase('learnedShapeletsAlgorithm', () => ts.learnedShapeletsAlgorithm(shapelets, { nShapelets: 1, length: 3 }), {
    failure: failureFixture(() => ts.learnedShapeletsAlgorithm(overflowing, { nShapelets: 1, length: 3 })),
  }),
  simulationCase('mstumpAlgorithm', () => ts.mstumpAlgorithm(channels, 8, { batch: 10 })),
  simulationCase('stampAlgorithm', () => ts.stampAlgorithm(series, 8, { batch: 10 }), { startOnly: true }),
  simulationCase('stompAlgorithm', () => ts.stompAlgorithm(series, 8, { batch: 10 })),
  simulationCase('stumpAlgorithm', () => ts.stumpAlgorithm(series, 8, { batch: 10 })),
  simulationCase('scrumpAlgorithm', () => ts.scrumpAlgorithm(series, 8, { percentage: 0.5, batch: 5 }), {
    startOnly: true,
  }),
  simulationCase('stimpAlgorithm', () => ts.stimpAlgorithm(series, { minM: 4, maxM: 8 }), { randomSteps: true }),
  solverCase('stlAlgorithm', () => ts.stlAlgorithm(series, { period: 12 }).algorithm, {
    skip: { 'R3.objective': passes, 'R3.stop': passes },
    failure: failureFixture(() => ts.stlAlgorithm(nearLimit, { period: 12 }).algorithm),
  }),
  solverCase('mstlAlgorithm', () => ts.mstlAlgorithm(series, { periods: [12, 6] }).algorithm, {
    skip: { 'R3.objective': passes, 'R3.stop': passes },
    failure: failureFixture(() => ts.mstlAlgorithm(nearLimit, { periods: [12, 6] }).algorithm),
  }),
  onlineCase('stumpiAlgorithm', () => ts.stumpiAlgorithm(history, 8, stream)),
  solverCase('vecmAlgorithm', () => ts.vecmAlgorithm(ts.vecmProblem(pairs)), {
    failure: failureFixture(() => ts.vecmAlgorithm(ts.vecmProblem(hugePairs))),
  }),
  solverCase('vecmAlgorithm:lbfgs', () => ts.vecmAlgorithm(ts.vecmProblem(pairs), { solver: { kind: 'lbfgs' } })),
  solverCase('shapeletDiscoveryAlgorithm', () => ts.shapeletDiscoveryAlgorithm(bumps, classes).algorithm, {
    skip: { 'R3.objective': scan, 'R3.stop': scan },
  }),
  solverCase('arimaFitAlgorithm', () => ts.arimaFitAlgorithm(series, ar1).algorithm),
  solverCase('etsFitAlgorithm', () => ts.etsFitAlgorithm(series, holt).algorithm, {
    failure: failureFixture(() => ts.etsFitAlgorithm(broken, holt).algorithm),
  }),
  solverCase('garchFitAlgorithm', () => ts.garchFitAlgorithm(series, {}).algorithm, {
    failure: failureFixture(() => ts.garchFitAlgorithm(broken, {}).algorithm),
  }),
  solverCase('asymmetricFitAlgorithm', () => ts.asymmetricFitAlgorithm(series, egarch).algorithm, {
    failure: failureFixture(() => ts.asymmetricFitAlgorithm(broken, egarch).algorithm),
  }),

  pathCase('arimaFit', (tracer, policy) => ts.arimaFit(series, ar1, { maxIterations: 5, tracer, policy })),
  pathCase('backtest', (tracer, policy) => ts.backtest(rivals, series, undefined, { tracer, policy })),
  pathCase('asymmetricFit', (tracer, policy) => ts.asymmetricFit(series, egarch, { maxIterations: 5, tracer, policy })),
  pathCase('cusum', (tracer, policy) => ts.cusum(series, { tracer, policy })),
  pathCase('pageHinkley', (tracer, policy) => ts.pageHinkley(series, { tracer, policy })),
  pathCase('etsFit', (tracer, policy) => ts.etsFit(series, holt, { maxIterations: 5, tracer, policy })),
  pathCase('findShapelets', (tracer, policy) => ts.findShapelets(bumps, classes, { tracer, policy })),
  pathCase('fitLearnedShapelets', (tracer, policy) =>
    ts.fitLearnedShapelets(shapelets, { nShapelets: 1, length: 3, tracer, policy }, 5),
  ),
  pathCase('garchFit', (tracer, policy) => ts.garchFit(series, {}, { maxIterations: 5, tracer, policy })),
  pathCase('innovations', (tracer, policy) => ts.innovations([1, 0.5, 0.25, 0.1], { tracer, policy })),
  pathCase('mstl', (tracer, policy) => ts.mstl(series, { periods: [12, 6], tracer, policy })),
  pathCase('mstump', (tracer, policy) => ts.mstump(channels, 8, { tracer, policy })),
  pathCase('scrump', (tracer, policy) => ts.scrump(series, 8, { percentage: 0.5, tracer, policy })),
  pathCase('selectArOrder', (tracer, policy) => ts.selectArOrder(series, 4, 'aic', { tracer, policy })),
  pathCase('selectCointegrationRank', (tracer, policy) =>
    ts.selectCointegrationRank(pairs, 0, 1, 'trace', 0.05, { tracer, policy }),
  ),
  pathCase('stamp', (tracer, policy) => ts.stamp(series, 8, { tracer, policy })),
  pathCase('stimp', (tracer, policy) => ts.stimp(series, { minM: 4, maxM: 6, tracer, policy })),
  pathCase('stl', (tracer, policy) => ts.stl(series, { period: 12, tracer, policy })),
  pathCase('stomp', (tracer, policy) => ts.stomp(series, 8, { tracer, policy })),
  pathCase('stump', (tracer, policy) => ts.stump(series, 8, { tracer, policy })),
  pathCase('vecmFit', (tracer, policy) => ts.vecmFit(pairs, { tracer, policy })),
]

export const notCovered: Readonly<Record<string, string>> = {}
