/**
 * Natural gradient boosting (NGBoost, Duan et al. 2020): boosting that fits a whole predictive distribution, one regression
 * tree per distribution parameter per round. Each round takes every row's gradient of a proper scoring rule (the log
 * score, or the CRPS) with respect to the row's parameters, divides it by the scoring rule's Riemannian metric (the Fisher
 * information for the log score) to make it the natural gradient, fits a tree to each parameter's component, picks one
 * scale by halving from 1 until the loss falls, and steps every row's parameters against the tree's output. Families:
 * normal and Laplace in (location, log scale), log-normal in (location, log scale) of the logarithm, and Poisson in the
 * log rate; the scores are `logScore` for all and `crps` for the normal and the Laplace.
 */

import { OmaiError, quantileOf } from '../base/index.ts'
import { type Distribution, laplace, logNormal, normal, poisson } from '../dists/index.ts'
import {
  type Chain,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/bases/observable.ts'
import { type FittedFacts, type LearnData, type Verbs, withDefaultScore } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, sampleWeightsOf, takeRows, targetVector } from '../estimator/validation.ts'
import { foldIn, permutation } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  div,
  exp,
  fromStorage,
  full,
  log,
  mul,
  neg,
  primalOf,
  promoteFloat,
  sign,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channelWriter,
  defineContract,
  divergedIfNotFinite,
  scalar,
} from '../trace/index.ts'
import { type GrowOptions, growTree, type TreeData } from '../trees/grow.ts'
import { type FittedTree, treeOutputs } from '../trees/tree.ts'
import { NGBOOST_FIT, NGBOOST_PREDICT, type NgboostFitChannels, type NgboostPredictChannels } from './channels.ts'

/** The families NGBoost fits. */
export type NgboostDist = 'normal' | 'laplace' | 'lognormal' | 'poisson'
/** The scoring rules: the log score (negative log likelihood) and the continuous ranked probability score. */
export type NgboostScore = 'logScore' | 'crps'

/** Hyperparameters of {@link ngboost}. */
export type NgboostHyper = {
  readonly dist: NgboostDist
  readonly score: NgboostScore
  /** Divide each row's gradient by the scoring rule's metric (the natural gradient); false: the ordinary gradient. */
  readonly natural: boolean
  readonly nEstimators: number
  readonly learningRate: number
  /** The regression trees fitted to each parameter's gradient. */
  readonly base: { readonly maxDepth: number; readonly minSamplesLeaf: number }
  /** The fraction of rows each round's trees and line search see (default 1). */
  readonly minibatchFrac: number
}

const SQRT_PI = Math.sqrt(Math.PI)
const T = (v: Value): Tensor => primalOf(v)
const column = (values: ArrayLike<number>): Tensor =>
  T(fromStorage(Float64Array.from(values), [values.length], 'float64'))
const one = (a: Tensor): Tensor => T(sub(1, a))

/** The columns of a parameter table, one tensor `[n]` per parameter. */
type Columns = readonly Tensor[]

/** A family: how its parameters are started, scored, differentiated and turned into a distribution. */
interface Family {
  /** Parameters per row. */
  readonly k: number
  /** Names of the internal parameters, in order. */
  readonly names: readonly string[]
  /** Throws unless every target is in the support. */
  check(y: ArrayLike<number>, who: string): void
  /** The marginal fit: the parameters of the constant model. */
  init(y: ArrayLike<number>, who: string): number[]
  dist(theta: Columns): Distribution
  mean(theta: Columns): Tensor
  /** The gradient of the negative log likelihood with respect to each internal parameter, and the Fisher information. */
  logGradient(theta: Columns, y: Tensor): Columns
  logMetric(theta: Columns): Columns
  /** The CRPS, its gradient and its metric, when the family has a closed form. */
  readonly crps?: {
    score(theta: Columns, y: Tensor): Tensor
    gradient(theta: Columns, y: Tensor): Columns
    metric(theta: Columns): Columns
  }
}

const mu = (theta: Columns): Tensor => theta[0] as Tensor
const scaleOf = (theta: Columns): Tensor => T(exp(theta[1] as Tensor))
const standard = normal(0, 1)

function spread(values: ArrayLike<number>, who: string, what: string): number {
  const n = values.length
  const mean = Array.from(values).reduce((a, b) => a + b, 0) / n
  const variance = Array.from(values).reduce((a, v) => a + (v - mean) ** 2, 0) / n
  if (!(variance > 0)) throw new OmaiError('value', `${who}: ${what} has no spread`)
  return Math.sqrt(variance)
}

const mean = (values: ArrayLike<number>): number => Array.from(values).reduce((a, b) => a + b, 0) / values.length

const FAMILIES: Record<NgboostDist, Family> = {
  normal: {
    k: 2,
    names: ['loc', 'log scale'],
    check: (y, who) => {
      if (Array.from(y).some((v) => !Number.isFinite(v))) throw new OmaiError('value', `${who}: targets must be finite`)
    },
    init: (y, who) => [mean(y), Math.log(spread(y, who, 'the target'))],
    dist: (theta) => normal(mu(theta), scaleOf(theta)),
    mean: (theta) => mu(theta),
    logGradient: (theta, y) => {
      const sigma = scaleOf(theta)
      const z = T(div(sub(y, mu(theta)), sigma))
      return [T(neg(div(z, sigma))), one(T(square(z)))]
    },
    logMetric: (theta) => [T(div(1, square(scaleOf(theta)))), T(full(mu(theta).shape, 2))],
    crps: {
      score: (theta, y) => {
        const sigma = scaleOf(theta)
        const z = T(div(sub(y, mu(theta)), sigma))
        const h = add(sub(mul(z, sub(mul(standard.cdf(z), 2), 1)), 1 / SQRT_PI), mul(standard.prob(z), 2))
        return T(mul(sigma, h))
      },
      gradient: (theta, y) => {
        const sigma = scaleOf(theta)
        const z = T(div(sub(y, mu(theta)), sigma))
        return [T(neg(sub(mul(standard.cdf(z), 2), 1))), T(mul(sigma, sub(mul(standard.prob(z), 2), 1 / SQRT_PI)))]
      },
      metric: (theta) => [T(div(1 / SQRT_PI, scaleOf(theta))), T(mul(scaleOf(theta), 1 / (2 * SQRT_PI)))],
    },
  },
  laplace: {
    k: 2,
    names: ['loc', 'log scale'],
    check: (y, who) => {
      if (Array.from(y).some((v) => !Number.isFinite(v))) throw new OmaiError('value', `${who}: targets must be finite`)
    },
    init: (y, who) => {
      const median = quantileOf(Array.from(y), 0.5)
      const deviation = mean(Array.from(y, (v) => Math.abs(v - median)))
      if (!(deviation > 0)) throw new OmaiError('value', `${who}: the target has no spread`)
      return [median, Math.log(deviation)]
    },
    dist: (theta) => laplace(mu(theta), scaleOf(theta)),
    mean: (theta) => mu(theta),
    logGradient: (theta, y) => {
      const b = scaleOf(theta)
      const d = T(sub(y, mu(theta)))
      return [T(neg(div(sign(d), b))), one(T(div(abs(d), b)))]
    },
    logMetric: (theta) => [T(div(1, square(scaleOf(theta)))), T(full(mu(theta).shape, 1))],
    crps: {
      score: (theta, y) => {
        const b = scaleOf(theta)
        const a = T(abs(sub(y, mu(theta))))
        return T(sub(add(a, mul(b, exp(neg(div(a, b))))), mul(b, 0.75)))
      },
      gradient: (theta, y) => {
        const b = scaleOf(theta)
        const d = T(sub(y, mu(theta)))
        const a = T(abs(d))
        const e = T(exp(neg(div(a, b))))
        return [T(neg(mul(sign(d), one(e)))), T(mul(b, sub(mul(e, add(1, div(a, b))), 0.75)))]
      },
      metric: (theta) => [T(div(0.5, scaleOf(theta))), T(mul(scaleOf(theta), 0.25))],
    },
  },
  lognormal: {
    k: 2,
    names: ['log loc', 'log log-scale'],
    check: (y, who) => {
      if (Array.from(y).some((v) => !(v > 0) || !Number.isFinite(v)))
        throw new OmaiError('value', `${who}: log-normal targets must be positive`)
    },
    init: (y, who) => {
      const logs = Array.from(y, Math.log)
      return [mean(logs), Math.log(spread(logs, who, 'the log of the target'))]
    },
    dist: (theta) => logNormal(mu(theta), scaleOf(theta)),
    mean: (theta) => T(exp(add(mu(theta), mul(square(scaleOf(theta)), 0.5)))),
    logGradient: (theta, y) => {
      const sigma = scaleOf(theta)
      const z = T(div(sub(log(y), mu(theta)), sigma))
      return [T(neg(div(z, sigma))), one(T(square(z)))]
    },
    logMetric: (theta) => [T(div(1, square(scaleOf(theta)))), T(full(mu(theta).shape, 2))],
  },
  poisson: {
    k: 1,
    names: ['log rate'],
    check: (y, who) => {
      if (Array.from(y).some((v) => !(v >= 0) || !Number.isInteger(v)))
        throw new OmaiError('value', `${who}: Poisson targets must be non-negative integers`)
    },
    init: (y, who) => {
      const m = mean(y)
      if (!(m > 0)) throw new OmaiError('value', `${who}: Poisson targets must not all be zero`)
      return [Math.log(m)]
    },
    dist: (theta) => poisson(exp(mu(theta))),
    mean: (theta) => T(exp(mu(theta))),
    logGradient: (theta, y) => [T(sub(exp(mu(theta)), y))],
    logMetric: (theta) => [T(exp(mu(theta)))],
  },
}

/** The family of a hyperparameter set, checked against its score. */
function familyOf(h: Pick<NgboostHyper, 'dist' | 'score'>, who: string): Family {
  const family = FAMILIES[h.dist]
  if (family === undefined) throw new OmaiError('value', `${who}: unknown distribution ${String(h.dist)}`)
  if (h.score === 'crps' && family.crps === undefined)
    throw new OmaiError(
      'value',
      `${who}: the crps score is available for the normal and Laplace families, not ${h.dist}`,
    )
  return family
}

/** The score of each row (the negative log likelihood, or the CRPS). */
function rowScore(family: Family, score: NgboostScore, theta: Columns, y: Tensor): Tensor {
  if (score === 'crps') return (family.crps as NonNullable<Family['crps']>).score(theta, y)
  return T(neg(family.dist(theta).logProb(y)))
}

/** The gradient of the score and the metric it is divided by for the natural gradient, one tensor per parameter. */
function gradientOf(family: Family, score: NgboostScore, theta: Columns, y: Tensor): { g: Columns; metric: Columns } {
  if (score === 'crps') {
    const crps = family.crps as NonNullable<Family['crps']>
    return { g: crps.gradient(theta, y), metric: crps.metric(theta) }
  }
  return { g: family.logGradient(theta, y), metric: family.logMetric(theta) }
}

/** The state of the algorithm: the parameters of every training row (parameter-major), the trees and scalings so far. */
export interface NgboostState {
  /** `[k * n]`: parameter j of row i at `j * n + i`. */
  readonly theta: Float64Array
  readonly stages: readonly (readonly FittedTree[])[]
  /** The line-search scale of each round. */
  readonly scalings: readonly number[]
  /** The mean score on the training rows after each round. */
  readonly trainScore: readonly number[]
  /** Set when the line search on all the rows found no scale that lowers the loss: the run is over. */
  readonly stalled?: boolean
  /** Minibatch rounds left out because no scale lowered the loss on their rows. */
  readonly empty?: number
}

/** Parameters of a fitted NGBoost model. */
export type NgboostParams = {
  readonly dist: NgboostDist
  readonly score: NgboostScore
  /** The marginal fit every row started from. */
  readonly init: number[]
  readonly stages: FittedTree[][]
  readonly scalings: number[]
  readonly learningRate: number
  readonly nFeatures: number
}

/** The paths an NGBoost session logs. */
export type NgboostPath = 'boost/round' | 'boost/trainLoss' | 'boost/scaling'

/** Verbs and facts of a fitted NGBoost model. */
export interface NgboostVerbs extends Verbs, FittedFacts {
  /** The mean of the predicted distribution, `[n]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The predicted distribution of each row: one distribution with batch shape `[n]`. */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** The same as `predictDistribution`. */
  readonly predictDist: (x: TensorLike) => Distribution
  /** The internal parameters of each row (location and log scale, or the log rate), `[n, k]`. */
  readonly parameters: (x: TensorLike) => Tensor
  /** The parameters after each round, `[n, k]` each. */
  readonly staged: (x: TensorLike) => Tensor[]
  /** The line-search scale of each round. */
  readonly scalings: readonly number[]
  readonly nFeaturesIn: number
}

/** An NGBoost estimator. */
export type NgboostEstimator = ObservableEstimator<
  NgboostHyper,
  NgboostState,
  NgboostParams,
  NgboostVerbs,
  NgboostPath,
  RegressorAnswers,
  NgboostFitChannels,
  NgboostPredictChannels
>

/** The parameters of each row after each round, from the start and the trees: one pass over the rounds. */
function stagedParameters(p: NgboostParams, x: TensorLike): Float64Array[] {
  const m = matrixView(x, 'ngboost', { nFeatures: p.nFeatures, allowNaN: true })
  const k = p.init.length
  const theta = new Float64Array(k * m.n)
  for (let j = 0; j < k; j++) theta.fill(p.init[j] ?? 0, j * m.n, (j + 1) * m.n)
  return p.stages.map((stage, round) => {
    const step = p.learningRate * (p.scalings[round] ?? 0)
    stage.forEach((tree, j) => {
      const out = toFlat(treeOutputs(tree, x))
      for (let i = 0; i < m.n; i++) theta[j * m.n + i] = (theta[j * m.n + i] ?? 0) - step * (out[i] ?? 0)
    })
    return Float64Array.from(theta)
  })
}

function parameterColumns(theta: ArrayLike<number>, k: number, n: number): Columns {
  return Array.from({ length: k }, (_, j) => column(Array.from({ length: n }, (_, i) => theta[j * n + i] ?? 0)))
}

/** The parameters after the last round (the marginal fit when there is none), and the number of rows. */
function finalParameters(p: NgboostParams, x: TensorLike, staged: readonly Float64Array[]): Float64Array {
  const last = staged.at(-1)
  if (last !== undefined) return last
  const n = matrixView(x, 'ngboost', { nFeatures: p.nFeatures, allowNaN: true }).n
  const theta = new Float64Array(p.init.length * n)
  for (let j = 0; j < p.init.length; j++) theta.fill(p.init[j] ?? 0, j * n, (j + 1) * n)
  return theta
}

/** Parameters `[k * n]` as a table `[n, k]`. */
function asTable(theta: Float64Array, k: number): Tensor<'float64'> {
  return T(stack(parameterColumns(theta, k, theta.length / k), 1)) as Tensor<'float64'>
}

/** Prediction of a fitted model: the parameters after each round, those of the last one and the distribution's mean. */
function ngboostChain(p: NgboostParams): Chain<RegressorAnswers, NgboostPredictChannels> {
  const family = familyOf(p, 'ngboost')
  const k = family.k
  return (x, step) => {
    const staged = step('rounds', () => stagedParameters(p, x))
    const final = step('parameters', () => finalParameters(p, x, staged()))
    const predicted = step('predicted', () => family.mean(parameterColumns(final(), k, final().length / k)))
    const parameters = step('parameter table', () => asTable(final(), k))
    const stages = step('stage table', () => {
      const tables = staged().map((theta) => asTable(theta, k))
      // A fit that kept no round has no stages: an empty table of the right shape.
      return (tables.length === 0 ? zeros([final().length / k, 0, k]) : stack(tables, 1)) as Tensor<'float64'>
    })
    return { answers: { predicted }, channels: { 'query/parameters': parameters, 'query/stages': stages } }
  }
}

function ngboostVerbs(
  p: NgboostParams,
  chain: (x: TensorLike) => PredictChain<RegressorAnswers, NgboostPredictChannels>,
): NgboostVerbs {
  const family = familyOf(p, 'ngboost')
  const k = family.k
  const parameters = (x: TensorLike): Tensor => chain(x).channels['query/parameters']()
  const distribution = (x: TensorLike): Distribution => {
    const table = parameters(x)
    return family.dist(Array.from({ length: k }, (_, j) => T(take(table, j, 1))))
  }
  return withDefaultScore('regressor', {
    predict: (x: TensorLike) => chain(x).answers.predicted(),
    predictDistribution: distribution,
    predictDist: distribution,
    parameters,
    staged: (x: TensorLike) => stagedParameters(p, x).map((theta) => asTable(theta, k)),
    scalings: p.scalings,
    nFeaturesIn: p.nFeatures,
  })
}

const GROW: Omit<GrowOptions, 'maxDepth' | 'minSamplesLeaf'> = {
  criterion: 'friedman_mse',
  splitter: 'best',
  minSamplesSplit: 2,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all',
  minImpurityDecrease: 0,
  record: 0,
}

/** The most times a round's scale is halved before the round takes no step. */
const MAX_HALVINGS = 30

/** NGBoost as an algorithm, one round per step. */
function ngboostAlgorithm(data: LearnData, h: NgboostHyper, name: string): Algorithm<NgboostState, NgboostPath> {
  const family = familyOf(h, name)
  const m = matrixView(data.x, name, { allowNaN: true })
  const n = m.n
  if (data.y === undefined) throw new OmaiError('value', `${name}: needs targets y`)
  const y = targetVector(data.y, name, n)
  family.check(y, name)
  const w = sampleWeightsOf(data.weights, n, name)
  const k = family.k
  const start = family.init(y, name)
  const yAll = column(y)
  const wAll = column(w)
  const weighted = (values: Tensor, weights: Tensor): number => {
    const total = toFlat(weights).reduce((a, b) => a + b, 0)
    return toFlat(mul(values, weights)).reduce((a, b) => a + b, 0) / total
  }
  const options: GrowOptions = { ...GROW, maxDepth: h.base.maxDepth, minSamplesLeaf: h.base.minSamplesLeaf }
  const batch = Math.max(2, Math.min(n, Math.round(h.minibatchFrac * n)))
  return {
    name,
    config: {
      nEstimators: h.nEstimators,
      learningRate: h.learningRate,
      dist: h.dist,
      score: h.score,
      natural: h.natural,
    },
    init: () => {
      const theta = new Float64Array(k * n)
      for (let j = 0; j < k; j++) theta.fill(start[j] ?? 0, j * n, (j + 1) * n)
      return {
        theta,
        stages: [],
        scalings: [],
        trainScore: [weighted(rowScore(family, h.score, parameterColumns(theta, k, n), yAll), wAll)],
      }
    },
    step: (s, ctx) => {
      const round = s.stages.length
      // The rows of this round's trees and line search: all of them, or a random minibatch (in increasing order).
      const bag =
        batch >= n
          ? undefined
          : Array.from(toFlat(permutation(foldIn(ctx.key, 0), n)).slice(0, batch)).sort((a, b) => a - b)
      const rowsOfBag = (t: Tensor): Tensor => (bag === undefined ? t : T(take(t, bag)))
      const thetaAll = parameterColumns(s.theta, k, n)
      const thetaBag = thetaAll.map(rowsOfBag)
      const yBag = rowsOfBag(yAll)
      const wBag = rowsOfBag(wAll)
      const { g, metric } = gradientOf(family, h.score, thetaBag, yBag)
      const mBag = bag === undefined ? m : takeRows(m, bag)
      const wFit = Float64Array.from(toFlat(wBag))
      const trees: FittedTree[] = g.map((gj, j) => {
        const target = h.natural ? T(div(gj, metric[j] as Tensor)) : gj
        const tree: TreeData = { x: mBag, y: Float64Array.from(toFlat(target)), w: wFit, classes: [] }
        return growTree(tree, options, { key: foldIn(ctx.key, j + 1) }).tree
      })
      const outAll = trees.map((tree) => T(treeOutputs(tree, data.x)))
      const bagOut = outAll.map(rowsOfBag)
      const before = weighted(rowScore(family, h.score, thetaBag, yBag), wBag)
      // Halve the scale from 1 until the loss on the round's rows falls.
      let rho = 1
      let found = false
      for (let step = 0; step <= MAX_HALVINGS; step++) {
        const moved = thetaBag.map((t, j) => T(sub(t, mul(bagOut[j] as Tensor, rho))))
        const after = weighted(rowScore(family, h.score, moved, yBag), wBag)
        if (Number.isFinite(after) && after < before) {
          found = true
          break
        }
        rho /= 2
      }
      // A round that cannot lower the loss is not kept. On all the rows the next round would be the same again, so the
      // run stops; another minibatch may still find a step.
      if (!found) return batch >= n ? { ...s, stalled: true } : { ...s, empty: (s.empty ?? 0) + 1 }
      const scale = h.learningRate * rho
      const moves = outAll.map((out) => toFlat(out))
      const theta = Float64Array.from(s.theta)
      for (let j = 0; j < k; j++)
        for (let i = 0; i < n; i++) theta[j * n + i] = (theta[j * n + i] ?? 0) - scale * (moves[j]?.[i] ?? 0)
      const train = weighted(rowScore(family, h.score, parameterColumns(theta, k, n), yAll), wAll)
      const write = channelWriter(ctx, NGBOOST_FIT)
      write('boost/round', () => round + 1)
      write('boost/trainLoss', () => train)
      write('boost/scaling', () => rho)
      return {
        ...s,
        theta,
        stages: [...s.stages, trees],
        scalings: [...s.scalings, rho],
        trainScore: [...s.trainScore, train],
      }
    },
    // No scale of the step lowers the loss on the whole data: the model's own stop test, so it ends converged.
    done: (s) => {
      if (s.stalled === true) return divergedIfNotFinite(s.theta) ?? 'converged'
      return (
        divergedIfNotFinite(s.theta) ?? (s.stages.length + (s.empty ?? 0) >= h.nEstimators ? 'completed' : undefined)
      )
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'a parameter left the finite numbers'
      if (status === 'converged')
        return `the line search found no scale that lowers the loss: ${s.stages.length} of ${h.nEstimators} rounds kept`
      const left = s.empty ?? 0
      return left === 0
        ? `all ${h.nEstimators} rounds done`
        : `all ${h.nEstimators} rounds done, ${left} left out for want of a step that lowers the loss`
    },
  }
}

/**
 * The score of each row under some distribution parameters, its gradient with respect to them, the scoring rule's metric
 * and the natural gradient (the gradient divided by the metric, which is diagonal for every family): what each NGBoost
 * round computes, laid open. The parameters are the internal ones: location and log scale for the normal, Laplace and
 * log-normal (of the logarithm), the log rate for the Poisson. The metric of the log score is the Fisher information
 * (`diag(1/sigma^2, 2)` for the normal); the metric of the CRPS is the Riemannian metric of its divergence, `2 * integral
 * of dF/dtheta_i dF/dtheta_j dy` (`diag(1/(sqrt(pi) sigma), sigma / (2 sqrt(pi)))` for the normal).
 *
 * @param dist - The family.
 * @param score - `logScore`, or `crps` for the normal and Laplace.
 * @param parameters - The parameters `[n, k]` (`k` is 2, or 1 for the Poisson).
 * @param y - The targets `[n]`.
 * @returns `score` `[n]`, and `gradient`, `metric` and `natural`, each `[n, k]`.
 * @throws OmaiError with code `value` for `crps` of a family without it, and `shape` for parameters or targets of the wrong
 *   shape.
 * @index function NGBoost score, gradient and natural gradient per row.
 * @example
 * ```ts
 * import { ngboostDerivatives } from 'omai-engine/ensembles'
 * import { toArray } from 'omai-engine/tensor'
 * const { natural } = ngboostDerivatives('normal', 'logScore', [[0, 0]], [2])
 * toArray(natural) // => [[-2, -1.5]]
 * ```
 */
export function ngboostDerivatives(
  dist: NgboostDist,
  score: NgboostScore,
  parameters: TensorLike,
  y: TensorLike,
): { readonly score: Tensor; readonly gradient: Tensor; readonly metric: Tensor; readonly natural: Tensor } {
  const family = familyOf({ dist, score }, 'ngboostDerivatives')
  const table = T(promoteFloat(parameters)[0] as Value)
  const targets = T(promoteFloat(y)[0] as Value)
  const n = targets.shape[0] ?? 0
  if (targets.shape.length !== 1 || table.shape.length !== 2 || table.shape[0] !== n || table.shape[1] !== family.k)
    throw new OmaiError(
      'shape',
      `ngboostDerivatives: parameters must be [${n}, ${family.k}] for a vector of ${n} targets`,
    )
  const theta = Array.from({ length: family.k }, (_, j) => T(take(table, j, 1)))
  const { g, metric } = gradientOf(family, score, theta, targets)
  const joined = (columns: Columns): Tensor => T(stack(columns, 1))
  return {
    score: rowScore(family, score, theta, targets),
    gradient: joined(g),
    metric: joined(metric),
    natural: joined(g.map((gj, j) => T(div(gj, metric[j] as Tensor)))),
  }
}

/** What {@link ngboost} takes: every hyperparameter is optional. */
export type NgboostOptions = Partial<Omit<NgboostHyper, 'base'>> & { readonly base?: Partial<NgboostHyper['base']> }

const ngboostDefaults = (o: NgboostOptions): NgboostHyper => ({
  dist: o.dist ?? 'normal',
  score: o.score ?? 'logScore',
  natural: o.natural ?? true,
  nEstimators: o.nEstimators ?? 500,
  learningRate: o.learningRate ?? 0.01,
  base: { maxDepth: o.base?.maxDepth ?? 3, minSamplesLeaf: o.base?.minSamplesLeaf ?? 1 },
  minibatchFrac: o.minibatchFrac ?? 1,
})

/**
 * Natural gradient boosting (NGBoost, Duan et al. 2020; the `ngboost` package): boosting of a whole predictive
 * distribution. Every row starts at the marginal fit of the family; each round computes every row's gradient of the
 * scoring rule with respect to the row's distribution parameters, divides it by the scoring rule's metric (the Fisher
 * information for the log score: `diag(1/sigma^2, 2)` for the normal in (mu, log sigma)) to get the natural gradient,
 * fits one regression tree per parameter to it, chooses one scale for the round by halving from 1 until the loss falls
 * (stored in `scalings`) and moves each row's parameters against the trees' outputs, scaled by the learning rate.
 * A round whose line search finds no scale that lowers the loss is not kept: on all the rows the run ends there
 * (`stopped`, with fewer than `nEstimators` rounds), and with a minibatch the next round tries other rows.
 * `natural: false` boosts the ordinary gradient instead (which the natural one beats when the scale varies a lot);
 * `minibatchFrac` fits each round on a random fraction of the rows. `withObservables` switches on the fit channels
 * `boost/round`, `boost/trainLoss` (the mean score) and `boost/scaling`, and the predict channels `query/parameters`
 * and `query/stages`.
 *
 * @param options - The `dist` (normal, laplace, lognormal or poisson), the `score` (logScore, or crps for the normal and
 *   the Laplace), `natural` (default true), `nEstimators` (500), `learningRate` (0.01), the `base` trees (`maxDepth` 3,
 *   `minSamplesLeaf` 1) and `minibatchFrac` (1).
 * @returns The estimator; a fitted model has `predictDistribution` (and `predictDist`), `predict` (the mean), `parameters`,
 *   `staged` and `scalings`.
 * @throws OmaiError with code `value` for an unknown family, `crps` of a family without it, or targets outside the family's
 *   support (the log-normal needs positive targets, the Poisson non-negative integers).
 * @reference T. Duan, A. Anand, D. Y. Ding, K. K. Thai, S. Basu, A. Ng and A. Schuler, NGBoost: Natural Gradient Boosting for Probabilistic Prediction, ICML (2020).
 * @concept boosting
 * @index estimator Natural gradient boosting of a predictive distribution (normal, Laplace, log-normal, Poisson).
 * @example
 * ```ts
 * import { ngboost } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40])
 * const y = x.map(([a = 0], i) => 2 * a + (i % 2 === 0 ? 0.1 : -0.1))
 * const fitted = ngboost({ nEstimators: 20, learningRate: 0.2 }).fit({ x, y }, { key: key(0) })
 * fitted.scalings.length // => 20
 * toFlat(fitted.predict([[0.5]])).map((v) => Math.round(v * 10) / 10) // => [1]
 * ```
 */
export function ngboost(options: NgboostOptions = {}): NgboostEstimator {
  checkOptions('ngboost', options, {
    learningRate: 'number',
    nEstimators: 'number',
    score: ['logScore', 'crps'],
    dist: ['poisson', 'normal', 'laplace', 'lognormal'],
    natural: 'boolean',
    minibatchFrac: 'number',
    base: 'any',
  })
  const defaults = ngboostDefaults(options)
  familyOf(defaults, 'ngboost')
  return observable<
    NgboostHyper,
    NgboostState,
    NgboostParams,
    NgboostVerbs,
    NgboostPath,
    RegressorAnswers,
    NgboostFitChannels,
    NgboostPredictChannels
  >({
    channels: { fit: NGBOOST_FIT, predict: NGBOOST_PREDICT },
    name: 'ngboost',
    kind: 'regressor',
    defaults,
    hyperSpace: (h) =>
      dict({
        nEstimators: int(1, Math.max(1000, h.nEstimators), { default: h.nEstimators, label: 'rounds' }),
        learningRate: real(0.001, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        dist: choice(['normal', 'laplace', 'lognormal', 'poisson'] as const, {
          default: h.dist,
          label: 'distribution',
        }),
        score: choice(['logScore', 'crps'] as const, { default: h.score, label: 'scoring rule' }),
        minibatchFrac: real(0.1, 1, { default: h.minibatchFrac, label: 'minibatch fraction' }),
      }),
    algorithm: (data, h) => ngboostAlgorithm(data, h, 'ngboost'),
    params: (state, data, h) => ({
      dist: h.dist,
      score: h.score,
      init: familyOf(h, 'ngboost').init(targetVector(data.y ?? [], 'ngboost'), 'ngboost'),
      stages: state.stages.map((s) => [...s]),
      scalings: [...state.scalings],
      learningRate: h.learningRate,
      nFeatures: matrixView(data.x, 'ngboost', { allowNaN: true }).d,
    }),
    chain: (p) => ngboostChain(p),
    verbs: (p, _h, chain) => ngboostVerbs(p, chain),
    maxSteps: (h) => h.nEstimators,
    contract: (): Contract<NgboostState, NgboostPath> =>
      // The fit channels are declared in `channels`; here is the tag of the loss.
      defineContract({
        'boost/trainLoss': scalar({
          description: 'the mean score on the training rows',
          direction: 'lower',
          quantity: 'objective',
        }),
      }) as unknown as Contract<NgboostState, NgboostPath>,
  })
}
