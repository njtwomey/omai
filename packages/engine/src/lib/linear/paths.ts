/**
 * Regularisation paths: coefficients as the penalty varies. The elastic-net and lasso paths by warm-started coordinate
 * descent (scikit-learn's `enet_path`), the ridge path from one SVD with its exact leave-one-out and GCV over the grid
 * (scikit-learn's `RidgeCV`), and cross-validated mean squared error along a path with the best and one-standard-error
 * choices of the penalty.
 *
 * @index function Regularisation paths over an alpha grid by warm-started coordinate descent.
 */

import { argminOf, OmaiError } from '../base/index.ts'
import { featureNamesOf, type LearnData, takeRows } from '../estimator/index.ts'
import {
  type CrossValidationCurve,
  crossValidationCurve,
  type Explained,
  type RegularisationPath,
  regularisationPath,
} from '../exposition/index.ts'
import { gcv, kFold, type Splitter, splitIndices } from '../learn/model-selection/index.ts'
import { ddot, dgemm, dgemv } from '../numerics/linalg/index.ts'
import { lassoCoordinateDescentGramAlgorithm } from '../optim/index.ts'
import { key as makeKey } from '../random/index.ts'
import { fromStorage, type TensorLike, toVector } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { centre, type Design, designOf, interceptFor, logGrid } from './design.ts'
import { penaltyFactorsOf, projectOutUnpenalised } from './penalty-factor.ts'
import { coordinateDescentSolve, svdOf, svdRidge } from './solvers.ts'

/** Options of {@link enetPath}. */
export interface EnetPathOptions {
  /** The L1 share (default 1, the lasso path). */
  readonly l1Ratio?: number
  /** The penalties, decreasing (default a log grid from alpha_max down to eps alpha_max). */
  readonly alphas?: readonly number[]
  /** Grid size (default 100, as scikit-learn). */
  readonly nAlphas?: number
  /** The grid's lower end relative to alpha_max (default 1e-3). */
  readonly eps?: number
  readonly fitIntercept?: boolean
  /** Coordinate-descent tolerance (default 1e-4). */
  readonly tol?: number
  readonly maxIterations?: number
  /**
   * Solve on the Gram matrix X^T X, formed once for the whole path (scikit-learn's `precompute`): `'auto'` (the
   * default) when there are more samples than features, where it makes each coordinate update O(d) instead of O(n).
   */
  readonly precompute?: boolean | 'auto'
  /**
   * A non-negative weight per coefficient on the penalty (glmnet's `penalty.factor`, as the linear model's):
   * 0 leaves a coefficient unpenalised. The grid's top then is the smallest penalty that zeroes every penalised one.
   */
  readonly penaltyFactor?: readonly number[]
}

/** The coefficients of an elastic net along a penalty grid. */
export interface EnetPath {
  readonly alphas: readonly number[]
  /** coefs[i][j]: feature j at alphas[i]. */
  readonly coefs: readonly (readonly number[])[]
  readonly intercepts: readonly number[]
  /** The duality gap at each penalty (per sample). */
  readonly gaps: readonly number[]
  readonly iterations: readonly number[]
}

/** The smallest penalty at which every coefficient is zero (scikit-learn's alpha_max). */
export function alphaMax(
  design: Design,
  l1Ratio: number,
  fitIntercept: boolean,
  penaltyFactor?: ArrayLike<number>,
): number {
  const factor = penaltyFactorsOf(penaltyFactor, design.x.d, 'alphaMax')
  if (factor?.some((f) => f === 0)) {
    const reduction = projectOutUnpenalised(design, factor, fitIntercept)
    return alphaMax(reduction.design, l1Ratio, false, reduction.factor)
  }
  const c = centre(design, fitIntercept)
  const { n, d } = design.x
  let best = 0
  for (let j = 0; j < d; j++) {
    let s = 0
    for (let i = 0; i < n; i++) s += (c.x[i * d + j] ?? 0) * (c.y[i] ?? 0)
    best = Math.max(best, Math.abs(s) / (factor?.[j] ?? 1))
  }
  const sw = design.w.reduce((a, b) => a + b, 0)
  return best / (sw * Math.max(l1Ratio, 1e-3))
}

/** The elastic-net path on a design, warm-started along the penalties (on the Gram matrix when it pays). */
export function pathOn(design: Design, alphas: readonly number[], options: EnetPathOptions): EnetPath {
  const factor = penaltyFactorsOf(options.penaltyFactor, design.x.d, 'pathOn')
  if (factor?.some((f) => f === 0)) {
    // Unpenalised coefficients are projected out, the path of the penalised ones computed, and they are recovered.
    const reduction = projectOutUnpenalised(design, factor, options.fitIntercept ?? true)
    const inner = pathOn(reduction.design, alphas, {
      ...options,
      fitIntercept: false,
      penaltyFactor: Array.from(reduction.factor),
    })
    const back = inner.coefs.map((coef) => reduction.recover(coef))
    return {
      ...inner,
      coefs: back.map((b) => Array.from(b.coef)),
      intercepts: back.map((b) => b.intercept),
    }
  }
  const precompute = options.precompute ?? 'auto'
  if (precompute === true || (precompute === 'auto' && design.x.n > design.x.d))
    return gramPathOn(design, alphas, options, factor)
  const l1Ratio = options.l1Ratio ?? 1
  const fitIntercept = options.fitIntercept ?? true
  const coefs: number[][] = []
  const intercepts: number[] = []
  const gaps: number[] = []
  const iterations: number[] = []
  let start: { coef: ArrayLike<number>; intercept: number } | undefined
  for (const alpha of alphas) {
    const s = coordinateDescentSolve(design, alpha, l1Ratio, fitIntercept, {
      tol: options.tol ?? 1e-4,
      maxIterations: options.maxIterations ?? 1000,
      ...(start === undefined ? {} : { start }),
      ...(factor === undefined ? {} : { penaltyFactor: factor }),
    })
    start = { coef: s.coef, intercept: s.intercept }
    coefs.push(Array.from(s.coef))
    intercepts.push(s.intercept)
    gaps.push(s.gap ?? Number.NaN)
    iterations.push(s.iterations)
  }
  return { alphas, coefs, intercepts, gaps, iterations }
}

/**
 * The path by coordinate descent on the Gram form: the design is centred and Q = X^T X, q = X^T y and |y|^2 formed once,
 * then each penalty warm-starts from the last (scikit-learn's `enet_path` with `precompute=True`).
 */
function gramPathOn(
  design: Design,
  alphas: readonly number[],
  options: EnetPathOptions,
  factor?: Float64Array,
): EnetPath {
  const l1Ratio = options.l1Ratio ?? 1
  const fitIntercept = options.fitIntercept ?? true
  const { n, d } = design.x
  const c = centre(design, fitIntercept)
  const s = design.w.reduce((a, b) => a + b, 0)
  const gram = fromStorage(dgemm(c.x, c.x, d, n, d, { transposeA: true }), [d, d], 'float64')
  const xty = fromStorage(dgemv(c.x, n, d, c.y, true), [d], 'float64')
  const yty = ddot(c.y, c.y)
  const coefs: number[][] = []
  const intercepts: number[] = []
  const gaps: number[] = []
  const iterations: number[] = []
  let start: Float64Array | undefined
  for (const alpha of alphas) {
    const algorithm = lassoCoordinateDescentGramAlgorithm(gram, xty, yty, alpha * l1Ratio * s, {
      tol: options.tol ?? 1e-4,
      l2: alpha * (1 - l1Ratio) * s,
      ...(start === undefined ? {} : { x0: start }),
      ...(factor === undefined ? {} : { penaltyFactor: factor }),
    })
    const r = runAlgorithm(algorithm, { maxSteps: options.maxIterations ?? 1000 })
    start = r.state.x
    coefs.push(Array.from(r.state.x))
    intercepts.push(fitIntercept ? interceptFor(c, r.state.x) : 0)
    gaps.push(r.state.gap / s)
    iterations.push(r.steps)
  }
  return { alphas, coefs, intercepts, gaps, iterations }
}

/** The penalty grid of a path. */
export function alphaGrid(design: Design, options: EnetPathOptions): number[] {
  if (options.alphas !== undefined) return [...options.alphas]
  const max = alphaMax(design, options.l1Ratio ?? 1, options.fitIntercept ?? true, options.penaltyFactor)
  return logGrid(max, options.eps ?? 1e-3, options.nAlphas ?? 100)
}

/** A path's exposition record. */
export function pathRecord(path: EnetPath, features: readonly string[], chosen?: number): RegularisationPath {
  return regularisationPath({
    penalties: path.alphas,
    features,
    coefficients: path.coefs,
    active: path.coefs.map((c) => c.flatMap((v, j) => (v !== 0 ? [j] : []))),
    gaps: path.gaps,
    ...(chosen === undefined ? {} : { chosen }),
  })
}

/**
 * The elastic-net (lasso, by default) regularisation path by warm-started coordinate descent (scikit-learn's
 * `enet_path` and `lasso_path`, with an intercept fitted by centring): coefficients, active sets and duality gaps
 * along a decreasing penalty grid.
 *
 * @param data - Features, targets and weights.
 * @param options - L1 share, grid, intercept and solver tolerance.
 * @returns The path, with its regularisation-path record.
 */
export function enetPath(data: LearnData, options: EnetPathOptions = {}): Explained<EnetPath> {
  const design = designOf(data, 'enetPath')
  const path = pathOn(design, alphaGrid(design, options), options)
  return { ...path, exposition: [pathRecord(path, featureNamesOf(data, design.x.d))] }
}

/**
 * The lasso path: {@link enetPath} with l1Ratio = 1.
 *
 * @param data - Features, targets and weights.
 * @param options - Grid, intercept and solver tolerance.
 * @returns The path, with its regularisation-path record.
 */
export function lassoPath(data: LearnData, options: Omit<EnetPathOptions, 'l1Ratio'> = {}): Explained<EnetPath> {
  return enetPath(data, { ...options, l1Ratio: 1 })
}

/**
 * The ridge path from one SVD: coefficients for each penalty of min |y - x beta - b|^2 + alpha |beta|^2 (scikit-learn's
 * Ridge scaling).
 *
 * @param data - Features, targets and weights.
 * @param alphas - The penalties.
 * @param fitIntercept - Whether to fit an intercept (default true).
 * @returns The coefficients per penalty, with the regularisation-path record.
 */
export function ridgePath(
  data: LearnData,
  alphas: TensorLike,
  fitIntercept = true,
): Explained<{ readonly alphas: readonly number[]; readonly coefs: readonly (readonly number[])[] }> {
  const alphasFlat = toVector(alphas, 'ridgePath')
  const design = designOf(data, 'ridgePath')
  const c = centre(design, fitIntercept)
  const coefs = svdRidge(c.x, design.x.n, design.x.d, c.y, alphasFlat).map((v) => Array.from(v))
  const record = regularisationPath({
    penalties: alphasFlat,
    features: featureNamesOf(data, design.x.d),
    coefficients: coefs,
  })
  return { alphas: alphasFlat, coefs, exposition: [record] }
}

/** Leave-one-out and generalised cross-validation of ridge over a penalty grid ({@link ridgeLoo}). */
export interface RidgeLoo {
  readonly alphas: readonly number[]
  /** The leave-one-out mean squared error at each penalty (scikit-learn RidgeCV's mean `cv_results_`). */
  readonly loo: readonly number[]
  /** Generalised cross-validation `n RSS / (n - df)^2` at each penalty (Golub, Heath and Wahba 1979). */
  readonly gcv: readonly number[]
  /** The effective degrees of freedom, the trace of the hat matrix (the intercept counted as one). */
  readonly df: readonly number[]
  /** The penalty with the smallest leave-one-out error, and the one with the smallest GCV (first of ties). */
  readonly bestLoo: number
  readonly bestGcv: number
}

/**
 * Exact leave-one-out and GCV of ridge regression over a penalty grid from one SVD of the centred design (scikit-learn's
 * `RidgeCV` with its efficient leave-one-out): with `X_c = U D V^T`, the fit shrinks each direction by
 * `d_a^2 / (d_a^2 + alpha)`, the leverages are `h_ii = 1/n + sum_a U_ia^2 d_a^2 / (d_a^2 + alpha)` (the intercept
 * unpenalised; drop the `1/n` without one) and the leave-one-out residual is `e_i / (1 - h_ii)`. The penalty is
 * scikit-learn's Ridge scaling, `|y - X beta - b|^2 + alpha |beta|^2`.
 *
 * @param data - Features and targets (unit weights).
 * @param alphas - The penalties (non-negative).
 * @param options - Whether to fit an intercept (default true).
 * @returns The leave-one-out errors, GCV scores and degrees of freedom per penalty, and the best penalties.
 * @throws OmaiError with code `value` for weighted data, a negative penalty or an empty grid.
 * @index function Ridge leave-one-out and GCV over a penalty grid from one SVD.
 * @example
 * ```ts
 * import { ridgeLoo } from 'omai-engine/linear'
 * const fit = ridgeLoo({ x: [[0], [1], [2], [3], [4]], y: [0.1, 0.9, 2.2, 2.8, 4.1] }, [0.01, 1, 100])
 * fit.bestLoo // => 0.01
 * fit.df.map((v) => Math.round(v * 1000) / 1000) // => [1.999, 1.909, 1.091]
 * ```
 */
export function ridgeLoo(
  data: LearnData,
  alphas: TensorLike,
  options: { readonly fitIntercept?: boolean } = {},
): RidgeLoo {
  const alphasFlat = toVector(alphas, 'ridgeLoo')
  const design = designOf(data, 'ridgeLoo')
  if (alphasFlat.length === 0 || alphasFlat.some((a) => !(a >= 0)))
    throw new OmaiError('value', 'ridgeLoo: the penalties must be a non-empty list of non-negative numbers')
  if (design.w.some((w) => w !== 1)) throw new OmaiError('value', 'ridgeLoo: sample weights are not supported')
  const fitIntercept = options.fitIntercept ?? true
  const { n, d } = design.x
  const c = centre(design, fitIntercept)
  const { u, s } = svdOf(c.x, n, d)
  const k = s.length
  const uty = s.map((_, a) => {
    let t = 0
    for (let i = 0; i < n; i++) t += (u[i * k + a] ?? 0) * (c.y[i] ?? 0)
    return t
  })
  const rcond = Math.max(n, d) * 2.220446049250313e-16 * (s[0] ?? 0)
  const rows = alphasFlat.map((alpha) => {
    const shrink = s.map((sa) => (alpha === 0 && sa <= rcond ? 0 : (sa * sa) / (sa * sa + alpha)))
    let rss = 0
    let loo = 0
    for (let i = 0; i < n; i++) {
      let fit = 0
      let h = fitIntercept ? 1 / n : 0
      for (let a = 0; a < k; a++) {
        const uia = u[i * k + a] ?? 0
        fit += uia * (shrink[a] ?? 0) * (uty[a] ?? 0)
        h += uia * uia * (shrink[a] ?? 0)
      }
      const e = (c.y[i] ?? 0) - fit
      rss += e * e
      loo += (e / (1 - h)) ** 2
    }
    const df = (fitIntercept ? 1 : 0) + shrink.reduce((p, q) => p + q, 0)
    return { loo: loo / n, gcv: gcv(rss, n, df), df }
  })
  const loo = rows.map((r) => r.loo)
  const scores = rows.map((r) => r.gcv)
  return {
    alphas: alphasFlat,
    loo,
    gcv: scores,
    df: rows.map((r) => r.df),
    bestLoo: alphasFlat[argminOf(loo)] ?? 0,
    bestGcv: alphasFlat[argminOf(scores)] ?? 0,
  }
}

/** Options of {@link cvPath}. */
export interface CvPathOptions extends EnetPathOptions {
  /** The splitter (default 5-fold without shuffling, as scikit-learn). */
  readonly cv?: Splitter
}

/** Cross-validated mean squared error along an elastic-net path. */
export interface CvPath {
  readonly alphas: readonly number[]
  /** mse[i][f]: test MSE at alphas[i] on fold f. */
  readonly mse: readonly (readonly number[])[]
  readonly bestAlpha: number
  /** The largest penalty within one standard error of the best. */
  readonly oneStandardErrorAlpha: number
  readonly curve: CrossValidationCurve
}

/**
 * Cross-validate an elastic-net path (scikit-learn's LassoCV and ElasticNetCV): the grid comes from the full data, each
 * fold's path is fitted on its training rows with warm starts and scored by mean squared error on its test rows.
 *
 * @param data - Features, targets and weights.
 * @param options - Path options and the splitter.
 * @returns The fold errors, the best and one-standard-error penalties and the cross-validation curve.
 * @throws OmaiError `value` when the splitter yields no folds.
 */
export function cvPath(data: LearnData, options: CvPathOptions = {}): CvPath {
  const design = designOf(data, 'cvPath')
  const alphas = alphaGrid(design, options)
  const folds = splitIndices(options.cv ?? kFold(5), { n: design.x.n }, makeKey(0))
  if (folds.length === 0) throw new OmaiError('value', 'cvPath: the splitter gave no folds')
  const { d } = design.x
  const take = (rows: Int32Array): Design => {
    return {
      x: takeRows(design.x, rows),
      y: Float64Array.from(rows, (r) => design.y[r] ?? 0),
      w: Float64Array.from(rows, (r) => design.w[r] ?? 0),
    }
  }
  const perFold = folds.map((fold) => {
    const train = take(fold.train)
    const test = take(fold.test)
    const path = pathOn(train, alphas, options)
    return path.coefs.map((coef, i) => {
      let se = 0
      let sw = 0
      for (let r = 0; r < test.x.n; r++) {
        const pred = (path.intercepts[i] ?? 0) + ddot(test.x.data.subarray(r * d, (r + 1) * d), coef)
        se += (test.w[r] ?? 0) * ((test.y[r] ?? 0) - pred) ** 2
        sw += test.w[r] ?? 0
      }
      return se / sw
    })
  })
  const mse = alphas.map((_, i) => perFold.map((f) => f[i] ?? Number.NaN))
  const curve = curveOf('alpha', alphas, mse, false, { scoreName: 'mean squared error', penalty: true })
  return {
    alphas,
    mse,
    bestAlpha: curve.best ?? alphas[0] ?? 0,
    oneStandardErrorAlpha: curve.oneStandardError ?? alphas[0] ?? 0,
    curve,
  }
}

/**
 * A cross-validation curve from per-fold scores: means, standard errors (standard deviation over folds / sqrt(folds)),
 * the best value and the one-standard-error choice (the largest value whose mean is within one standard error of the
 * best, values assumed ordered from most to least regularised or the reverse).
 *
 * @param parameter - The parameter's name.
 * @param values - Its values.
 * @param scores - scores[i][f]: value i on fold f.
 * @param higherIsBetter - The score's direction.
 * @param names - What the scores are, and whether the parameter is a penalty.
 * @returns The curve.
 */
export function curveOf(
  parameter: string,
  values: TensorLike,
  scores: readonly (readonly number[])[],
  higherIsBetter: boolean,
  names: { readonly scoreName?: string; readonly penalty?: boolean } = {},
): CrossValidationCurve {
  const valuesFlat = toVector(values, 'curveOf')
  const means = scores.map((s) => s.reduce((a, b) => a + b, 0) / Math.max(s.length, 1))
  const ses = scores.map((s, i) => {
    const m = means[i] ?? 0
    const k = s.length
    if (k < 2) return 0
    const v = s.reduce((a, b) => a + (b - m) ** 2, 0) / (k - 1)
    return Math.sqrt(v / k)
  })
  const sign = higherIsBetter ? -1 : 1
  const bestIndex = argminOf(means.map((m) => sign * m))
  const bestMean = means[bestIndex] ?? 0
  const target = higherIsBetter ? bestMean - (ses[bestIndex] ?? 0) : bestMean + (ses[bestIndex] ?? 0)
  let one = bestIndex
  let largest = valuesFlat[bestIndex] ?? 0
  for (const [i, m] of means.entries()) {
    const ok = higherIsBetter ? m >= target : m <= target
    if (ok && (valuesFlat[i] ?? 0) > largest) {
      largest = valuesFlat[i] ?? 0
      one = i
    }
  }
  return crossValidationCurve({
    parameter,
    values: valuesFlat,
    meanScores: means,
    standardErrors: ses,
    foldScores: scores,
    higherIsBetter,
    best: valuesFlat[bestIndex] ?? 0,
    oneStandardError: valuesFlat[one] ?? 0,
    ...names,
  })
}
