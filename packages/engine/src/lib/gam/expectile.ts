/**
 * Expectile regression with smooth terms: the tau-expectile of the response as an additive function, fitted by least
 * asymmetrically weighted squares (LAWS). Each round weights a row by `2 tau` above the fit and `2 (1 - tau)` below it
 * and solves the penalised least squares of `gam` with those weights, until no row changes side. At `tau = 0.5` the
 * weights are 1 and the fit is the Gaussian additive model. Several levels give a picture of the spread and the skew of
 * the response along each covariate.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type ObservableEstimator,
  observable,
  type RegressorAnswers,
  targetVector,
} from '../learn/index.ts'
import { dict, real } from '../space/index.ts'
import {
  abs,
  add,
  fromStorage,
  full,
  greater,
  item,
  matmul,
  mean,
  mul,
  notEqual,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  onceChannel,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { assemblePenalty, gram, penaltyStructure, selectLogLambda, solvePenalised } from './penalised.ts'
import { buildDesign, evaluateDesign, type GamDesign, type GamTerm } from './terms.ts'

const WHO = 'expectileGam'
type F = Tensor<'float64'>

/** The options of {@link expectileGamAlgorithm}. */
export interface ExpectileGamOptions {
  /** The terms of the additive predictor (default one `s` per column). */
  readonly terms?: readonly GamTerm[] | undefined
  /** The expectile level in (0, 1) (default 0.5, the mean). */
  readonly tau?: number
  /** The smoothing parameter of every penalty, or one per penalty. By default GCV chooses them at every reweighting. */
  readonly lambda?: number | readonly number[] | undefined
}

/** The state of {@link expectileGamAlgorithm}. */
export interface ExpectileGamState {
  /** The coefficients `[p]`. */
  readonly coef: F
  /** The fitted expectile at each row `[n]`. */
  readonly fitted: F
  /** The weights this fit was solved with `[n]`. */
  readonly weights: F
  /** The log smoothing parameters, one per penalty. */
  readonly logLambda: F
  /** The mean asymmetric squared loss `|tau - 1[r < 0]| r^2`. */
  readonly loss: number
  /** The effective degrees of freedom of the fit. */
  readonly edf: number
  /** How many rows are on the other side of this fit than their weight says. */
  readonly flipped: number
  readonly iteration: number
}

/** What every round of {@link expectileGamAlgorithm} can report. */
export interface ExpectileGamChannels {
  readonly loss: RealSteps
  readonly flipped: RealSteps
  readonly edf: RealSteps
  readonly fitted: TensorSteps
  readonly weights: TensorSteps
}

/**
 * The channels of {@link expectileGamAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { expectileGamChannels } from 'omai-engine/gam'
 * Object.keys(expectileGamChannels) // => ['loss', 'flipped', 'edf', 'fitted', 'weights']
 * ```
 */
export const expectileGamChannels: ChannelTable<ExpectileGamChannels> = {
  loss: stepChannels.real('mean asymmetric squared loss', 'lower'),
  flipped: stepChannels.real('rows whose residual changed sign against their weight', 'lower'),
  edf: stepChannels.real('effective degrees of freedom'),
  fitted: stepChannels.float64('fitted expectile at the training rows', 'rows'),
  weights: stepChannels.float64('weight of each row in this solve', 'rows'),
}

const weightsAt = (y: F, fitted: F, tau: number): F =>
  where(greater(sub(y, fitted), 0) as Tensor, 2 * tau, 2 * (1 - tau)) as F

const lossOf = (y: F, fitted: F, tau: number): number => {
  const r = sub(y, fitted) as F
  return item(mean(mul(abs(sub(tau, where(greater(r, 0) as Tensor, 0, 1))), square(r))))
}

const designTensor = (design: GamDesign, X: Float64Array, n: number): F => fromStorage(X, [n, design.p], 'float64') as F

/**
 * LAWS for an expectile additive model. The first state is the penalised least-squares fit of the mean (every weight 1);
 * each step reweights the rows by the side of the current fit they are on and solves again. With fixed smoothing
 * parameters the problem is convex and piecewise quadratic, so it stops at its exact minimiser once no row changes side.
 * Shape-constrained terms (`s(0, { shape: 'increasing' })`) are honoured, as in `gam`.
 *
 * @param data - The covariates `x` `[n, d]` and the response `y` `[n]`.
 * @param options - The terms, the level and the smoothing parameters.
 * @returns The algorithm.
 * @throws OmaiError `value` for a level outside (0, 1), a negative smoothing parameter or a wrong number of them.
 * @reference W. K. Newey and J. L. Powell, Asymmetric least squares estimation and testing (Econometrica 55, 1987).
 * @reference S. K. Schnabel and P. H. C. Eilers, Optimal expectile smoothing (Computational Statistics and Data
 *   Analysis 53, 2009).
 * @index algorithm Expectile additive model by asymmetrically weighted least squares.
 * @example
 * ```ts
 * import { expectileGamAlgorithm } from 'omai-engine/gam'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = Array.from({ length: 30 }, (_, i) => [i / 29])
 * const y = x.map((_, i) => (i % 3) - 1)
 * runAlgorithm(expectileGamAlgorithm({ x, y }, { tau: 0.9, lambda: 10 }), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function expectileGamAlgorithm(
  data: LearnData,
  options: ExpectileGamOptions = {},
): Algorithm<ExpectileGamState, keyof ExpectileGamChannels> {
  const tau = options.tau ?? 0.5
  if (!(tau > 0 && tau < 1)) throw new OmaiError('value', `${WHO}: tau must be in (0, 1)`)
  const m = matrixView(data.x, WHO, { minSamples: 2 })
  const y = tensor(Array.from(targetVector(data.y ?? [], WHO, m.n))) as F
  const design = buildDesign(data.x, options.terms)
  const structure = penaltyStructure(design)
  const count = structure.blocks.length
  const fixed =
    options.lambda === undefined
      ? undefined
      : typeof options.lambda === 'number'
        ? toFlat(full([count], options.lambda))
        : options.lambda
  if (fixed !== undefined && (fixed.length !== count || fixed.some((v) => !(v >= 0))))
    throw new OmaiError('value', `${WHO}: needs ${count} smoothing parameters, none negative`)
  const X = designTensor(design, design.X, m.n)

  const solve = (weights: F, start: readonly number[], iteration: number): ExpectileGamState => {
    const g = gram(design.X, m.n, design.p, weights, y, design.constraints)
    // A zero smoothing parameter is a log of minus infinity; the floor is far below any effect on the fit.
    const logLambda =
      fixed === undefined
        ? selectLogLambda(g, structure, start, 'gcv').logLambda
        : fixed.map((v) => Math.log(Math.max(v, 1e-300)))
    const solution = solvePenalised(g, assemblePenalty(structure, logLambda))
    const coef = fromStorage(solution.beta, [design.p], 'float64') as F
    const fitted = reshape(matmul(X, reshape(coef, [design.p, 1])), [m.n]) as F
    const next = weightsAt(y, fitted, tau)
    return {
      coef,
      fitted,
      weights,
      logLambda: tensor(logLambda) as F,
      loss: lossOf(y, fitted, tau),
      edf: solution.edfTotal,
      flipped: item(sum(where(notEqual(next, weights) as Tensor, 1, 0))),
      iteration,
    }
  }

  return {
    name: 'expectile-gam',
    config: { tau, lambda: fixed === undefined ? 'gcv' : [...fixed] },
    schema: channels({
      metrics: {
        loss: { description: expectileGamChannels.loss.description, direction: 'lower', quantity: 'objective' },
        flipped: { description: expectileGamChannels.flipped.description, direction: 'lower', quantity: 'change' },
        edf: { description: expectileGamChannels.edf.description },
      },
      tensors: {
        fitted: { role: 'state', description: expectileGamChannels.fitted.description, shape: ['n'] },
        weights: { role: 'state', description: expectileGamChannels.weights.description, shape: ['n'] },
      },
    }),
    init: () => solve(full([m.n], 1) as F, toFlat(full([count], 0)), 0),
    step: (s) => solve(weightsAt(y, s.fitted, tau), toFlat(s.logLambda), s.iteration + 1),
    done: (s) => (!Number.isFinite(s.loss) ? 'diverged' : s.flipped === 0 ? 'converged' : undefined),
    reason: (s) =>
      !Number.isFinite(s.loss)
        ? 'the loss is not finite'
        : s.flipped === 0
          ? 'every row is on the side its weight says'
          : undefined,
    observe: (s) => ({
      metrics: { loss: s.loss, flipped: s.flipped, edf: s.edf },
      tensors: {
        fitted: { role: 'state', value: s.fitted },
        weights: { role: 'state', value: s.weights },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ExpectileGamState,
  }
}

/** The hyperparameters of {@link expectileGam}. */
export interface ExpectileGamHyper {
  readonly terms: readonly GamTerm[] | undefined
  readonly tau: number
  readonly lambda: number | readonly number[] | undefined
  /** The most reweightings. */
  readonly maxIter: number
}

/** The fitted parameters of {@link expectileGam}: plain JSON. */
export type ExpectileGamParams = {
  readonly coef: number[]
  readonly logLambda: number[]
  readonly edf: number
  /** The training covariates, which the bases are built from. */
  readonly x: number[][]
}

/** What a fitted {@link expectileGam} offers. */
export interface ExpectileGamVerbs {
  /** The expectile at new rows `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The mean asymmetric squared loss at the fitted level on a labelled dataset (lower is better). */
  readonly loss: (data: LearnData) => number
  /** The coefficient of determination of the prediction (of interest near tau = 0.5). */
  readonly score: (data: LearnData) => number
  /** The effective degrees of freedom. */
  readonly edf: number
}

/** The fit channels of {@link expectileGam}. */
export interface ExpectileGamFitChannels {
  readonly 'solver/loss': RealSteps
  readonly 'solver/flipped': RealSteps
  readonly 'solver/edf': RealSteps
  readonly 'solver/fitted': TensorSteps
  readonly 'solver/weights': TensorSteps
}

/** The predict channels of {@link expectileGam}. */
export interface ExpectileGamPredictChannels {
  readonly 'query/design': F
}

const FIT: ChannelTable<ExpectileGamFitChannels> = {
  'solver/loss': expectileGamChannels.loss,
  'solver/flipped': expectileGamChannels.flipped,
  'solver/edf': expectileGamChannels.edf,
  'solver/fitted': expectileGamChannels.fitted,
  'solver/weights': expectileGamChannels.weights,
}

const PREDICT: ChannelTable<ExpectileGamPredictChannels> = {
  'query/design': onceChannel('the basis functions at each query', valueTypes.float64(['queries', 'p'])),
}

/**
 * An additive model of an expectile (expectreg's `expectreg.ls`, the smooth form of expectile regression): `predict`
 * gives the tau-expectile of the response as a sum of smooth terms. Fit several levels to see how the spread changes
 * along a covariate; unlike quantiles the loss is smooth, and each level is a sequence of weighted least squares.
 *
 * @concept generalized-additive-models
 * @index estimator Additive model of a conditional expectile.
 * @example
 * ```ts
 * import { expectileGam, s } from 'omai-engine/gam'
 * import { toFlat } from 'omai-engine/tensor'
 * // A spread that grows along x: the upper expectile rises above the middle.
 * const x = Array.from({ length: 60 }, (_, i) => [i / 59])
 * const y = x.map(([v = 0], i) => ((i % 2) * 2 - 1) * v)
 * const at = (tau: number) => toFlat(expectileGam.with({ tau, terms: [s(0, { k: 6 })] }).fit({ x, y }).predict([[0.9]]))[0] ?? 0
 * at(0.9) > at(0.5) + 0.4 // => true
 * ```
 */
export const expectileGam: ObservableEstimator<
  ExpectileGamHyper,
  ExpectileGamState,
  ExpectileGamParams,
  ExpectileGamVerbs,
  never,
  RegressorAnswers,
  ExpectileGamFitChannels,
  ExpectileGamPredictChannels
> = observable<
  ExpectileGamHyper,
  ExpectileGamState,
  ExpectileGamParams,
  ExpectileGamVerbs,
  never,
  RegressorAnswers,
  ExpectileGamFitChannels,
  ExpectileGamPredictChannels
>({
  name: 'gam/expectile',
  kind: 'regressor',
  defaults: { terms: undefined, tau: 0.5, lambda: undefined, maxIter: 100 },
  hyperSpace: (h) => dict({ tau: real(0.01, 0.99, { default: h.tau, label: 'expectile level' }) }),
  algorithm: (data, h) => expectileGamAlgorithm(data, h),
  maxSteps: (h) => h.maxIter,
  params: (s, data): ExpectileGamParams => {
    const m = matrixView(data.x, WHO)
    return {
      coef: toFlat(s.coef),
      logLambda: toFlat(s.logLambda),
      edf: s.edf,
      x: toArray(fromStorage(m.data, [m.n, m.d], 'float64')) as number[][],
    }
  },
  channels: { fit: FIT, predict: PREDICT },
  chain: (p, h) => {
    let built: GamDesign | undefined
    const design = (): GamDesign => {
      built ??= buildDesign(p.x, h.terms)
      return built
    }
    const chain: Chain<RegressorAnswers, ExpectileGamPredictChannels> = (x, step) => {
      const rows = step('query/design', () => {
        const { X, n } = evaluateDesign(design(), x)
        return designTensor(design(), X, n)
      })
      const predicted = step('predicted', () => {
        const at = rows()
        return reshape(matmul(at, reshape(tensor(p.coef), [design().p, 1])), [at.shape[0] as number]) as F
      })
      return { answers: { predicted }, channels: { 'query/design': rows } }
    }
    return chain
  },
  verbs: (p, h, chain) => {
    const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
    const truthOf = (data: LearnData): F => tensor(Array.from(targetVector(data.y ?? [], WHO))) as F
    return {
      predict,
      loss: (data) => lossOf(truthOf(data), predict(data.x) as F, h.tau),
      score: (data) => {
        const truth = truthOf(data)
        const residual = item(sum(square(sub(truth, predict(data.x))))) as number
        const total = item(sum(square(sub(truth, mean(truth))))) as number
        return total === 0 ? 0 : 1 - residual / total
      },
      edf: p.edf,
    }
  },
})
