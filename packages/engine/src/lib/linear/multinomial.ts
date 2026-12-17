/**
 * The multinomial logit (softmax regression) as a generalised linear model for an unordered categorical response:
 * `P(y = c | x) = exp(x w_c + b_c) / sum_k exp(x w_k + b_k)`. Without a penalty the model is identified by fixing the
 * first class as the reference (statsmodels' `MNLogit`); with a ridge penalty all classes keep their own weights
 * (scikit-learn's multinomial `LogisticRegression`). `multinomialAlgorithm` runs Newton steps with the exact Hessian
 * (so it converges in a handful of iterations) and `multinomial` is the classifier on the iterative base, with
 * class probabilities, the logits and a Wald table of the free coefficients.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { categorical } from '../dists/index.ts'
import type { CoefficientTable, Exposition } from '../exposition/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  encodeLabels,
  type LearnData,
  type MatrixView,
  matrixView,
  observable,
  sampleWeightsOf,
  withDefaultScore,
} from '../learn/index.ts'
import { dpotrf, dpotrs } from '../numerics/linalg/index.ts'
import { analyticObjective, type SmoothProblem, smoothSolvers, solverRecordChannels } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { dict, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  concat,
  div,
  exp,
  expandDims,
  eye,
  fromStorage,
  item,
  logSoftmax,
  matmul,
  mul,
  neg,
  oneHot,
  ones,
  reshape,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tile,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import type { Algorithm, ObservationOf } from '../trace/index.ts'
import { type ChannelTable, type RealSteps, stepChannels, type TensorSteps } from '../trace/index.ts'
import { outputsChain } from './_chains.ts'
import { infNorm, newtonAt, type SlotState, slotAlgorithm } from './_slot.ts'
import {
  CLASS_SCORE_PREDICT,
  type ClassScorePredictChannels,
  type LinearClassifier,
  MULTINOMIAL_FIT,
  type MultinomialFitChannels,
} from './channels.ts'
import { waldTable } from './inference.ts'

/** A multinomial problem: features, class indices, weights and the number of classes. */
export interface MultinomialProblem {
  readonly x: MatrixView
  readonly codes: ArrayLike<number>
  readonly w: ArrayLike<number>
  readonly nClasses: number
}

/** Read a multinomial problem from learn data. */
export function multinomialProblemOf(
  data: LearnData,
  who: string,
): { readonly problem: MultinomialProblem; readonly classes: readonly number[] } {
  const x = matrixView(data.x, who)
  const { classes, codes } = encodeLabels(data.y ?? [], who, x.n)
  if (classes.length < 2) throw new OmaiError('value', `${who}: needs at least two classes`)
  return { problem: { x, codes, w: sampleWeightsOf(data.weights, x.n, who), nClasses: classes.length }, classes }
}

/** Options of {@link multinomialAlgorithm}. */
export interface MultinomialOptions {
  /** A ridge penalty `alpha |W|^2 / 2` on the slopes, per unit weight (default 0, which fixes class 0 as the reference). */
  readonly alpha?: number
  readonly fitIntercept?: boolean
  /** Stop when the largest gradient entry falls below this (default 1e-10). */
  readonly tol?: number
  /** The solver, a value of `smoothSolvers.space` (default Newton at `tol`). */
  readonly solver?: SpaceValue
  /** The run's key (for the stochastic solver's batches). */
  readonly key?: Key
  /** Also observe the solver's own records of each step (`SlotSpec.records`), as the estimator does. */
  readonly records?: boolean
}

/** The state of {@link multinomialAlgorithm}. */
export type MultinomialState = SlotState & {
  /** The free coefficients, class by class: slopes then intercept (classes 1 to C - 1 without a penalty, all with one). */
  readonly theta: number[]
  /** The penalised mean negative log-likelihood. */
  readonly objective: number
  readonly gradient: number
  readonly evaluations: number
  readonly stalled: boolean
}

/** The classes whose coefficients are free: all of them with a penalty, all but the first without. */
const freeClasses = (nClasses: number, alpha: number): number[] =>
  Array.from({ length: nClasses }, (_, c) => c).filter((c) => alpha > 0 || c > 0)

/**
 * The softmax probabilities `[n, C]` for logits `[n, C]` (row-wise, shifted by the row maximum).
 *
 * @param logits - Row-major logits.
 * @param nClasses - C.
 * @returns The probabilities.
 * @example
 * ```ts
 * import { softmaxRows } from 'omai-engine/linear'
 * Array.from(softmaxRows([0, 0], 2)) // => [0.5, 0.5]
 * ```
 */
export function softmaxRows(logits: ArrayLike<number>, nClasses: number): Float64Array {
  const n = logits.length / nClasses
  const out = new Float64Array(logits.length)
  for (let i = 0; i < n; i++) {
    let mx = Number.NEGATIVE_INFINITY
    for (let c = 0; c < nClasses; c++) mx = Math.max(mx, logits[i * nClasses + c] ?? 0)
    let total = 0
    for (let c = 0; c < nClasses; c++) {
      const e = Math.exp((logits[i * nClasses + c] ?? 0) - mx)
      out[i * nClasses + c] = e
      total += e
    }
    for (let c = 0; c < nClasses; c++) out[i * nClasses + c] = (out[i * nClasses + c] ?? 0) / total
  }
  return out
}

/** The design matrix `Z = [x, 1]` (the intercept column when fitted) and its transpose, as tensors. */
function designOf(problem: MultinomialProblem, fitIntercept: boolean): { readonly z: Value; readonly zT: Value } {
  const { x } = problem
  const features = fromStorage(x.data, [x.n, x.d], 'float64')
  const z = fitIntercept ? concat([features, ones([x.n, 1])], 1) : features
  return { z, zT: transpose(z) }
}

/**
 * The Hessian of the penalised mean objective of the multinomial logit at class probabilities `probs` (`[n, C]`): with
 * the design rows `z_i = (x_i, 1)` it is the block matrix whose block for the free classes `(c, c')` is
 * `scale sum_i w_i p_ic (delta_cc' - p_ic') z_i z_i'`, plus `alpha W scale` on the slope entries of the diagonal (`W` the
 * total weight: `scale = 1 / W` is the Hessian of the mean objective, `scale = 1` the information of the weighted
 * sum). Each block is one product `Z' diag(coefficient) Z` of the tensor library (its blocked kernel), and the blocks
 * of `(c, c')` and `(c', c)` are equal, so only the upper triangle of blocks is formed: `F (F + 1) / 2` products of
 * `r x n` by `n x r` instead of `n F^2 r^2` scalar updates through closures.
 */
function multinomialHessian(
  problem: MultinomialProblem,
  design: { readonly z: Value; readonly zT: Value },
  probs: Value,
  free: readonly number[],
  alpha: number,
  fitIntercept: boolean,
  scale: number,
): Float64Array {
  const { w, x } = problem
  const { n, d } = x
  const r = d + (fitIntercept ? 1 : 0)
  const totalWeight = Array.from({ length: n }, (_, i) => w[i] ?? 0).reduce((a, b) => a + b, 0)
  const weights = mul(fromStorage(Float64Array.from(w), [n], 'float64'), scale)
  const columns = free.map((c) => reshape(sliceAxis(probs, 1, c, c + 1), [n]))
  const block = (f: number, g: number): Value => {
    // The coefficient w_i p_ic (delta - p_ic') of each row, a column that scales the design rows.
    const coefficient = mul(weights, mul(columns[f] as Value, sub(f === g ? 1 : 0, columns[g] as Value)))
    return matmul(design.zT, mul(design.z, expandDims(coefficient, 1)))
  }
  // Only the upper triangle of blocks is formed; the block (c', c) is the one of (c, c').
  const upper = free.map((_, f) => free.map((__, g) => (g >= f ? block(f, g) : undefined)))
  const blocks = free.map((_, f) => free.map((__, g) => (g >= f ? upper[f]?.[g] : upper[g]?.[f]) as Value))
  const slopes = concat([ones([d]), zeros([r - d])], 0)
  const penalty = mul(eye(free.length * r), mul(tile(slopes, [free.length]), alpha * scale * totalWeight))
  return (
    add(
      concat(
        blocks.map((row) => concat(row, 1)),
        0,
      ),
      penalty,
    ) as Tensor
  ).data as Float64Array
}

/**
 * The multinomial objective as a smooth problem for the solver slot: the penalised mean negative log-likelihood
 * `-sum_i w_i log p_{i, y_i} / W + alpha |W|^2 / 2` with its exact gradient and Hessian, so Newton's method converges in
 * a handful of iterations and every other smooth solver minimises the same function. The logits, probabilities,
 * gradient and Hessian are products of the tensor library (`Z Theta'`, `(P - Y)' Z`, `Z' diag Z`), and the last point's
 * evaluation is kept, so a solver that asks for the value, the gradient and the Hessian at one point pays for one pass.
 *
 * @param problem - Features, class indices and weights.
 * @param options - The penalty and the intercept.
 * @returns The objective over the free coefficients (class by class: slopes then intercept) and the start (zeros).
 * @example
 * ```ts
 * import { multinomialSmoothProblem } from 'omai-engine/linear'
 * import { matrixView } from 'omai-engine/learn'
 * const x = matrixView([[0], [1], [2], [3], [0.5], [2.5]], 'demo')
 * multinomialSmoothProblem({ x, codes: [0, 0, 1, 2, 1, 2], w: [1, 1, 1, 1, 1, 1], nClasses: 3 }).x0.length // => 4
 * ```
 */
export function multinomialSmoothProblem(problem: MultinomialProblem, options: MultinomialOptions = {}): SmoothProblem {
  const alpha = options.alpha ?? 0
  const fitIntercept = options.fitIntercept ?? true
  const { x, codes, w, nClasses: C } = problem
  const { n, d } = x
  const r = d + (fitIntercept ? 1 : 0)
  const free = freeClasses(C, alpha)
  const F = free.length
  const m = F * r
  const total = Array.from({ length: n }, (_, i) => w[i] ?? 0).reduce((a, b) => a + b, 0)
  const design = designOf(problem, fitIntercept)
  const share = expandDims(mul(fromStorage(Float64Array.from(w), [n], 'float64'), 1 / total), 1)
  const weights = fromStorage(Float64Array.from(w), [n], 'float64')
  const targets = oneHot(fromStorage(Int32Array.from(codes), [n], 'int32'), C)
  const freeTargets = sliceAxis(targets, 1, C - F, C)
  const slopes = concat([ones([d]), zeros([r - d])], 0)
  const evaluate = (theta: ArrayLike<number>): { objective: number; grad: Float64Array; probs: Value } => {
    const coefficients = reshape(fromStorage(Float64Array.from(theta), [m], 'float64'), [F, r])
    const scores = matmul(design.z, transpose(coefficients))
    // The reference class (all but the first free) has logit zero.
    const logits = alpha > 0 ? scores : concat([zeros([n, 1]), scores], 1)
    const logProbs = logSoftmax(logits, 1)
    const probs = exp(logProbs)
    const nll = neg(sum(mul(weights, sum(mul(targets, logProbs), 1))))
    const penalised = mul(coefficients, slopes)
    const objective = add(div(nll, total), mul(sum(mul(penalised, penalised)), alpha / 2))
    const residual = sub(sliceAxis(probs, 1, C - F, C), freeTargets)
    const gradient = add(matmul(transpose(mul(residual, share)), design.z), mul(penalised, alpha))
    return { objective: item(objective), grad: (gradient as Tensor).data as Float64Array, probs }
  }
  // The solvers ask for the value, the gradient and the Hessian at the same point one after another.
  let last: { readonly theta: Float64Array; readonly result: ReturnType<typeof evaluate> } | undefined
  const at = (theta: ArrayLike<number>): ReturnType<typeof evaluate> => {
    if (last !== undefined && last.theta.length === m && last.theta.every((v, i) => v === theta[i])) return last.result
    const result = evaluate(theta)
    last = { theta: Float64Array.from(theta), result }
    return result
  }
  return {
    objective: analyticObjective({
      value: (t) => at(t).objective,
      gradient: (t) => at(t).grad,
      hessian: (t) => multinomialHessian(problem, design, at(t).probs, free, alpha, fitIntercept, 1 / total),
    }),
    x0: new Float64Array(m),
  }
}

/** What {@link multinomialAlgorithm} writes. */
export interface MultinomialChannels {
  readonly objective: RealSteps
  readonly gradient: RealSteps
  readonly gradNorm: RealSteps
  readonly step: RealSteps
  readonly coefficients: TensorSteps<'float64'>
}

/**
 * The channels of {@link multinomialAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { multinomialChannels } from 'omai-engine/linear'
 * Object.keys(multinomialChannels) // => ['objective', 'gradient', 'gradNorm', 'step', 'coefficients']
 * ```
 */
export const multinomialChannels: ChannelTable<MultinomialChannels> = {
  objective: stepChannels.real('the penalised mean negative log-likelihood', 'lower'),
  gradient: stepChannels.real('the largest gradient entry', 'lower'),
  gradNorm: stepChannels.real(
    'the Euclidean norm of the gradient at the iterate (the stop is on its infinity norm, `tol`)',
    'lower',
  ),
  step: stepChannels.real('the length of the last step'),
  coefficients: stepChannels.float64('the free coefficients, class by class', 'coefficients'),
}

/**
 * Multinomial logistic regression as a traced algorithm over the solver slot: any solver of `smoothSolvers` minimises
 * {@link multinomialSmoothProblem} (default Newton with the exact Hessian). It logs `objective`, `gradient`, `gradNorm`,
 * `step` and the tensor `coefficients`.
 *
 * @param problem - Features, class indices and weights.
 * @param options - The penalty, the intercept, the tolerance and the solver.
 * @returns The algorithm.
 * @example
 * ```ts
 * import { multinomialAlgorithm } from 'omai-engine/linear'
 * import { matrixView } from 'omai-engine/learn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = matrixView([[0], [1], [2], [3], [0.5], [2.5], [1.5], [3.5]], 'demo')
 * const problem = { x, codes: [0, 0, 1, 2, 1, 2, 0, 2], w: [1, 1, 1, 1, 1, 1, 1, 1], nClasses: 3 }
 * runAlgorithm(multinomialAlgorithm(problem), { maxSteps: 50 }).status // => 'converged'
 * ```
 */
export function multinomialAlgorithm(
  problem: MultinomialProblem,
  options: MultinomialOptions = {},
): Algorithm<MultinomialState, keyof MultinomialChannels> {
  const alpha = options.alpha ?? 0
  const tol = options.tol ?? 1e-10
  const m = freeClasses(problem.nClasses, alpha).length * (problem.x.d + ((options.fitIntercept ?? true) ? 1 : 0))
  const solver = options.solver ?? newtonAt(tol)
  return slotAlgorithm<MultinomialState>({
    name: 'multinomial',
    config: { alpha, fitIntercept: options.fitIntercept ?? true, tol, classes: problem.nClasses, solver } as Json,
    schema: {
      metrics: {
        objective: {
          description: multinomialChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        gradient: {
          description: multinomialChannels.gradient.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors: {
        coefficients: { role: 'param', description: multinomialChannels.coefficients.description, shape: [m] },
      },
    },
    problem: multinomialSmoothProblem(problem, options),
    solver,
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.records === undefined ? {} : { records: options.records }),
    tol,
    view: (r, evaluations, stalled) => ({
      theta: Array.from(r.x),
      objective: r.value,
      gradient: infNorm(r.grad),
      evaluations,
      stalled,
    }),
    observe: (s): ObservationOf<MultinomialChannels> => ({
      metrics: { objective: s.objective, gradient: s.gradient },
      tensors: { coefficients: { role: 'param', value: s.theta, shape: [m] } },
    }),
  })
}

/** The hyperparameters of {@link multinomial}. */
export interface MultinomialHyper {
  /** The ridge penalty per unit weight (default 0). */
  readonly alpha: number
  readonly fitIntercept: boolean
  readonly tol: number
  readonly maxIter: number
  /** How the likelihood is minimised: a value of `smoothSolvers.space` (default Newton, whose steps use the exact Hessian). */
  readonly solver: SpaceValue
}

/** The fitted parameters of {@link multinomial}. */
export type MultinomialParams = {
  /** The class labels, ascending. */
  readonly classes: number[]
  /** The weights `[C][d]` (a zero row for the reference class when unpenalised). */
  readonly coef: number[][]
  readonly intercept: number[]
  /** The reference class label, or null when every class has its own weights (penalised). */
  readonly reference: number | null
  readonly logLikelihood: number
  /** The covariance of the free coefficients (inverse information of the weighted sum), `[m][m]`. */
  readonly covariance: number[][]
  readonly iterations: number
  readonly converged: boolean
}

/** What a fitted multinomial model offers. */
export interface MultinomialVerbs {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  /** Class probabilities `[m, C]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The logits `[m, C]`. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly predictDistribution: (x: TensorLike) => ReturnType<typeof categorical>
  readonly featureImportances: number[]
  readonly score: (data: LearnData) => number
}

const MULTINOMIAL_DEFAULTS: MultinomialHyper = {
  alpha: 0,
  fitIntercept: true,
  tol: 1e-10,
  maxIter: 100,
  solver: newtonAt(1e-10),
}

function paramsOf(
  problem: MultinomialProblem,
  classes: readonly number[],
  h: MultinomialHyper,
  s: MultinomialState,
): MultinomialParams {
  const { x, codes, w, nClasses: C } = problem
  const { n, d } = x
  const r = d + (h.fitIntercept ? 1 : 0)
  const free = freeClasses(C, h.alpha)
  const m = free.length * r
  const coef = Array.from({ length: C }, () => new Array<number>(d).fill(0))
  const intercept = new Array<number>(C).fill(0)
  free.forEach((c, f) => {
    for (let k = 0; k < d; k++) (coef[c] as number[])[k] = s.theta[f * r + k] ?? 0
    if (h.fitIntercept) intercept[c] = s.theta[f * r + d] ?? 0
  })
  const logits = new Float64Array(n * C)
  for (let i = 0; i < n; i++)
    for (let c = 0; c < C; c++) {
      let t = intercept[c] ?? 0
      for (let k = 0; k < d; k++) t += (x.data[i * d + k] ?? 0) * (coef[c]?.[k] ?? 0)
      logits[i * C + c] = t
    }
  const probs = softmaxRows(logits, C)
  let ll = 0
  for (let i = 0; i < n; i++) ll += (w[i] ?? 0) * Math.log(Math.max(probs[i * C + (codes[i] ?? 0)] ?? 0, 1e-300))
  // The covariance (the inverse of the information of the weighted sum) is only formed when it is read: the Wald table
  // asks for it, a fit for prediction does not, and it costs about as much as one Newton step.
  let covariance: number[][] | undefined
  const covarianceOf = (): number[][] => {
    const info = multinomialHessian(
      problem,
      designOf(problem, h.fitIntercept),
      fromStorage(probs, [n, C], 'float64'),
      free,
      h.alpha,
      h.fitIntercept,
      1,
    )
    const chol = dpotrf(info, m)
    const out = Array.from({ length: m }, () => new Array<number>(m).fill(Number.NaN))
    if (chol.info === 0)
      for (let c = 0; c < m; c++) {
        const e = new Float64Array(m)
        e[c] = 1
        const col = dpotrs(chol.factor, e, m)
        for (let a = 0; a < m; a++) (out[a] as number[])[c] = col[a] ?? 0
      }
    return out
  }
  return {
    classes: [...classes],
    coef,
    intercept,
    reference: h.alpha > 0 ? null : (classes[0] ?? null),
    logLikelihood: ll,
    get covariance(): number[][] {
      covariance ??= covarianceOf()
      return covariance
    },
    iterations: s.evaluations,
    converged: s.gradient <= h.tol,
  }
}

function tableOf(p: MultinomialParams, h: MultinomialHyper): CoefficientTable {
  const d = p.coef[0]?.length ?? 0
  const classIndices = p.classes.map((_, c) => c).filter((c) => p.reference === null || c > 0)
  const names: string[] = []
  const estimates: number[] = []
  for (const c of classIndices) {
    for (let k = 0; k < d; k++) {
      names.push(`${p.classes[c]}:x${k}`)
      estimates.push(p.coef[c]?.[k] ?? 0)
    }
    if (h.fitIntercept) {
      names.push(`${p.classes[c]}:intercept`)
      estimates.push(p.intercept[c] ?? 0)
    }
  }
  const m = estimates.length
  const cov = Float64Array.from(
    { length: m * m },
    (_, idx) => p.covariance[Math.floor(idx / m)]?.[idx % m] ?? Number.NaN,
  )
  return waldTable(names, estimates, cov)
}

/** The query chain of multinomial regression: the logit of every class, the probabilities and the chosen class. */
function multinomialChain(p: MultinomialParams): Chain<ClassifierAnswers, ClassScorePredictChannels> {
  const C = p.classes.length
  const linear = outputsChain(p.coef, p.intercept, 'multinomial', false, 'query/score')
  return (x, step) => {
    const { channels } = linear(x, step)
    const score = channels['query/score']
    const proba = step('proba', (): Tensor => {
      const logits = score().data as Float64Array
      return fromStorage(softmaxRows(logits, C), [logits.length / C, C], 'float64')
    })
    const predicted = step('predicted', (): Tensor => {
      const logits = score().data as Float64Array
      const n = logits.length / C
      return fromStorage(
        Float64Array.from({ length: n }, (_, i) => {
          let best = 0
          for (let c = 1; c < C; c++) if ((logits[i * C + c] ?? 0) > (logits[i * C + best] ?? 0)) best = c
          return p.classes[best] ?? Number.NaN
        }),
        [n],
        'float64',
      )
    })
    return { answers: { predicted, proba }, channels }
  }
}

/**
 * Multinomial logistic regression (softmax regression; statsmodels' `MNLogit`, scikit-learn's multinomial
 * `LogisticRegression`): class probabilities `softmax(x W + b)` for unordered classes. Unpenalised, the first class is
 * the reference with zero weights and the Wald table covers the others; with `alpha > 0` every class has its own
 * weights. A session adds one Newton step per iteration (`solver/objective`, `solver/gradient`,
 * `solver/coefficients`).
 *
 * @param hyper - `alpha`, `fitIntercept`, `tol`, `maxIter`.
 * @returns The estimator.
 * @index estimator Multinomial logistic (softmax) regression.
 * @example
 * ```ts
 * import { multinomial } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [0.5], [2.5], [1.5], [3.5], [0.2], [2.2], [1.2], [3.2]]
 * const y = [0, 0, 1, 2, 0, 2, 1, 2, 0, 2, 0, 1]
 * const f = multinomial().fit({ x, y })
 * toFlat(f.predictProba([[1]])).reduce((a, b) => a + b, 0) // => 1
 * ```
 */
export function multinomial(
  hyper: Partial<MultinomialHyper> = {},
): LinearClassifier<
  MultinomialHyper,
  MultinomialState,
  MultinomialParams,
  MultinomialVerbs,
  MultinomialFitChannels,
  ClassScorePredictChannels
> {
  return observable<
    MultinomialHyper,
    MultinomialState,
    MultinomialParams,
    MultinomialVerbs,
    never,
    ClassifierAnswers,
    MultinomialFitChannels,
    ClassScorePredictChannels
  >(
    {
      name: 'multinomial',
      kind: 'classifier',
      defaults: MULTINOMIAL_DEFAULTS,
      hyperSpace: (h) =>
        dict({ alpha: real(0, Math.max(10, h.alpha), { default: h.alpha }), solver: smoothSolvers.space }),
      algorithm: (data, h, key) =>
        multinomialAlgorithm(multinomialProblemOf(data, 'multinomial').problem, { ...h, key, records: true }),
      maxSteps: (h) => h.maxIter,
      params: (s, data, h) => {
        const { problem, classes } = multinomialProblemOf(data, 'multinomial')
        return paramsOf(problem, classes, h, s)
      },
      channels: { fit: MULTINOMIAL_FIT, predict: CLASS_SCORE_PREDICT },
      onRequest: Object.keys(solverRecordChannels),
      chain: (p) => multinomialChain(p),
      verbs: (p, _h, chain) => {
        const d = p.coef[0]?.length ?? 0
        const proba = (x: TensorLike): Tensor => chain(x).answers.proba()
        const base = {
          classes: p.classes,
          nFeaturesIn: d,
          predictProba: proba,
          decisionFunction: (x: TensorLike): Tensor => chain(x).channels['query/score'](),
          predictDistribution: (x: TensorLike): ReturnType<typeof categorical> => categorical({ probs: proba(x) }),
          predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
          featureImportances: Array.from({ length: d }, (_, k) =>
            p.coef.reduce((a, row) => a + Math.abs(row[k] ?? 0), 0),
          ),
        }
        return { ...base, score: withDefaultScore('classifier', base).score ?? ((): number => Number.NaN) }
      },
      records: (s, data, h): readonly Exposition[] => {
        const { problem, classes } = multinomialProblemOf(data, 'multinomial')
        return [tableOf(paramsOf(problem, classes, h, s), h)]
      },
    },
    { ...MULTINOMIAL_DEFAULTS, ...hyper },
  )
}
