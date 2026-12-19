/**
 * Elastic-net paths for generalised linear models (glmnet): the coefficients of a GLM family along a decreasing grid of
 * penalties, each fit warm-started at the one before and solved by the penalised GLM core (IRLS with coordinate
 * descent inside for the L1 part), with columns standardised for the penalty, per-feature penalty factors and an offset;
 * and the same path cross-validated by held-out deviance, with the best and one-standard-error penalties.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { DispersionFamily, Link, LinkName } from '../dists/families/index.ts'
import { type LearnData, takeData } from '../estimator/index.ts'
import type { CrossValidationCurve } from '../exposition/index.ts'
import { kFold, type Splitter, splitIndices } from '../learn/model-selection/index.ts'
import type { Key } from '../random/index.ts'
import {
  add,
  div,
  greater,
  item,
  matmul,
  mul,
  ones,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  take,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import { type TraceTarget, traceGrid } from '../trace/index.ts'
import { designOf, designPredictor, logGrid, matrixTensor, vectorTensor } from './design.ts'
import { type FamilyName, familyOf, fitLinear, linearModelDefaults } from './model.ts'
import { curveOf } from './paths.ts'
import { penaltyFactorsOf } from './penalty-factor.ts'

/** Options of {@link glmPath}. */
export interface GlmPathOptions extends TraceTarget {
  /** The response family. */
  readonly family: FamilyName
  /** The link (default the family's). */
  readonly link?: LinkName
  /** The Tweedie power (default 1.5). */
  readonly power?: number
  /** The negative binomial's alpha (default 1). */
  readonly nbAlpha?: number
  /** The L1 share of the penalty (default 1, the lasso; 0 is ridge, whose grid starts as for 0.001). */
  readonly l1Ratio?: number
  /** The number of penalties (default 100). */
  readonly nAlphas?: number
  /** The smallest penalty as a fraction of the largest (default 1e-3). */
  readonly alphaMinRatio?: number
  /** Scale each column to unit weighted standard deviation for the penalty (default true); coefficients are returned unscaled. */
  readonly standardise?: boolean
  readonly fitIntercept?: boolean
  /** A weight per feature on the penalty: 0 leaves it unpenalised, Infinity out of the model (default all 1). */
  readonly penaltyFactor?: readonly number[]
  /** An explicit decreasing grid, instead of one computed from the data. */
  readonly alphas?: readonly number[]
  /** Iterations of the IRLS at each penalty (default 200). */
  readonly maxIterations?: number
  /** Tolerance of the IRLS at each penalty (default 1e-6). */
  readonly tol?: number
}

/** The coefficients of a GLM along a penalty path. */
export interface GlmPath {
  /** The penalties, decreasing. */
  readonly alphas: readonly number[]
  /** coefs[j][i]: feature j at alphas[i], on the original scale. */
  readonly coefs: readonly (readonly number[])[]
  readonly intercepts: readonly number[]
  /** The training deviance at each penalty. */
  readonly deviance: readonly number[]
  /** The number of non-zero coefficients at each penalty. */
  readonly df: readonly number[]
  /** The deviance of the model with the unpenalised terms only. */
  readonly nullDeviance: number
  /** The smallest penalty at which every penalised coefficient is zero. */
  readonly alphaMax: number
}

/**
 * The means of the model without features (only the intercept, when fitted, and the offset): Fisher scoring on the
 * intercept, exact in one step without an offset.
 */
function interceptOnly(
  family: DispersionFamily,
  link: Link,
  y: Tensor,
  w: Tensor,
  offset: Tensor | undefined,
): { readonly intercept: number; readonly mu: Tensor } {
  let b = item(link.link(div(sum(mul(w, y)), sum(w))))
  if (!Number.isFinite(b)) b = 0
  const meansAt = (intercept: number): Tensor =>
    primalOf(link.inverse(offset === undefined ? add(zeros(y.shape), intercept) : add(offset, intercept))) as Tensor
  for (let step = 0; step < (offset === undefined ? 1 : 50); step++) {
    const mu = meansAt(b)
    const slope = mul(family.variance(mu), link.derivative(mu))
    const move = item(div(sum(div(mul(w, sub(y, mu)), slope)), sum(div(w, mul(slope, link.derivative(mu))))))
    b += move
    if (Math.abs(move) < 1e-12) break
  }
  return { intercept: b, mu: meansAt(b) }
}

/**
 * The coefficients of a penalised GLM along a decreasing grid of penalties (glmnet): the largest penalty is the
 * smallest one that zeroes every penalised coefficient (from the score at the model with the unpenalised terms only),
 * the grid runs log-spaced down from it, and each fit starts at the one before. Columns are standardised for the
 * penalty unless `standardise: false`, and an offset in `data.offset` enters every fit.
 *
 * @param data - Features, targets, optional weights and offset.
 * @param options - The family and link, `l1Ratio`, the grid (`nAlphas`, `alphaMinRatio` or `alphas`), `standardise`,
 * `penaltyFactor`.
 * @returns The path: penalties, coefficients [feature][penalty], intercepts, training deviance and non-zero counts.
 * @throws OmaiError `value` when every feature is unpenalised or left out, or an option is out of range.
 * @index function Elastic-net path for GLM families with warm starts, standardisation, offset and penalty factors.
 * @example
 * ```ts
 * import { glmPath } from 'omai-engine/linear'
 * const x = [[0, 1], [1, 0], [2, 1], [3, 0], [4, 1], [5, 0], [6, 1], [7, 0]]
 * const y = [0, 1, 0, 2, 3, 3, 6, 9]
 * const path = glmPath({ x, y }, { family: 'poisson', nAlphas: 5 })
 * path.alphas.length // => 5
 * path.df[0] // => 0
 * (path.df[4] ?? 0) >= 1 // => true
 * ```
 */
export function glmPath(data: LearnData, options: GlmPathOptions): GlmPath {
  return traceGrid(
    'glmPath',
    options,
    {
      alpha: { description: 'the penalty at this point of the path' },
      deviance: { description: 'training deviance at this penalty', direction: 'lower', quantity: 'objective' },
      df: { description: 'number of non-zero coefficients at this penalty' },
    },
    () => fitGlmPath(data, options),
    (path) => ({ alpha: path.alphas, deviance: path.deviance, df: path.df }),
  )
}

/** The path itself, without the tape. */
function fitGlmPath(data: LearnData, options: GlmPathOptions): GlmPath {
  const who = 'glmPath'
  const design = designOf(data, who, { offset: true })
  const { n, d } = design.x
  const l1Ratio = options.l1Ratio ?? 1
  const fitIntercept = options.fitIntercept ?? true
  const nAlphas = options.nAlphas ?? 100
  const ratio = options.alphaMinRatio ?? 1e-3
  if (!(l1Ratio >= 0 && l1Ratio <= 1)) throw new OmaiError('value', `${who}: l1Ratio must be in [0, 1]`)
  if (!(Number.isInteger(nAlphas) && nAlphas >= 1))
    throw new OmaiError('value', `${who}: nAlphas must be a positive integer`)
  if (!(ratio > 0 && ratio < 1)) throw new OmaiError('value', `${who}: alphaMinRatio must be in (0, 1)`)
  const factorList = Array.from(toFlat(ones([d])), (one, j) => options.penaltyFactor?.[j] ?? one)
  const factors = penaltyFactorsOf(options.penaltyFactor, d, who, true) ?? Float64Array.from(factorList)
  const base = linearModelDefaults({
    family: options.family,
    ...(options.link === undefined ? {} : { link: options.link }),
    ...(options.power === undefined ? {} : { power: options.power }),
    ...(options.nbAlpha === undefined ? {} : { nbAlpha: options.nbAlpha }),
    l1Ratio,
    fitIntercept,
    maxIterations: options.maxIterations ?? 200,
    tol: options.tol ?? 1e-6,
  })
  const { family, link } = familyOf(base)
  const y = vectorTensor(design.y)
  const w = vectorTensor(design.w)
  const offset = design.offset === undefined ? undefined : vectorTensor(design.offset)
  const total = item(sum(w))
  // Unit weighted standard deviation per column for the penalty (a constant column keeps scale 1).
  const x = matrixTensor(design.x.data, n, d)
  const centred = sub(x, div(matmul(w, x), total))
  const sd = sqrt(div(matmul(w, square(centred)), total))
  const scale = options.standardise === false ? ones([d]) : (where(greater(sd, 0), sd, 1) as Tensor)
  const xs = primalOf(div(x, scale)) as Tensor
  const scaleFlat = toFlat(scale)
  const free = Array.from(factors.keys()).filter((j) => factors[j] === 0)
  const penalised = Array.from(factors.keys()).filter((j) => (factors[j] ?? 1) > 0 && Number.isFinite(factors[j]))
  if (penalised.length === 0) throw new OmaiError('value', `${who}: every feature is unpenalised or left out`)
  // The model with the unpenalised terms only: where the path starts, and the start of its first fit.
  const startCoef = Array.from(toFlat(zeros([d])))
  let intercept0: number
  let mu0: Tensor
  if (free.length > 0) {
    const nullHyper = linearModelDefaults({ ...base, alpha: 0, l1Ratio: 0 })
    const columns = take(xs, free, 1) as Tensor
    const fit = fitLinear(
      { x: columns, y, weights: w, ...(offset === undefined ? {} : { offset }) },
      nullHyper,
      {},
      who,
    )
    free.forEach((j, k) => {
      startCoef[j] = fit.params.coef[k] ?? 0
    })
    intercept0 = fit.params.intercept
    mu0 = primalOf(
      link.inverse(vectorTensor(designPredictor(fit.design, fit.params.coef, fit.params.intercept))),
    ) as Tensor
  } else if (fitIntercept) {
    const r = interceptOnly(family, link, y, w, offset)
    intercept0 = r.intercept
    mu0 = r.mu
  } else {
    intercept0 = 0
    mu0 = primalOf(link.inverse(offset ?? zeros([n]))) as Tensor
  }
  const nullDeviance = item(family.deviance(y, mu0, w))
  // d deviance / (2 sum w) / d beta_j at the start, the penalty at which the first penalised coefficient moves.
  const working = div(mul(w, sub(y, mu0)), mul(family.variance(mu0), link.derivative(mu0)))
  const score = toFlat(matmul(working, xs))
  const effective = Math.max(l1Ratio, 1e-3)
  const alphaMax = Math.max(
    1e-12,
    maxOf(penalised.map((j) => Math.abs(score[j] ?? 0) / (total * (factors[j] ?? 1) * effective))),
  )
  const alphas = options.alphas === undefined ? logGrid(alphaMax, ratio, nAlphas) : [...options.alphas]
  const coefs = alphas.length === 0 ? [] : Array.from(factors.keys(), () => [] as number[])
  const intercepts: number[] = []
  const deviance: number[] = []
  const df: number[] = []
  let start = { coef: startCoef, intercept: intercept0 }
  for (const alpha of alphas) {
    const fit = fitLinear(
      { x: xs, y, weights: w, ...(offset === undefined ? {} : { offset }) },
      linearModelDefaults({ ...base, alpha, penaltyFactor: Array.from(factors) }),
      { start },
      who,
    )
    const mu = link.inverse(vectorTensor(designPredictor(fit.design, fit.params.coef, fit.params.intercept)))
    start = { coef: fit.params.coef, intercept: fit.params.intercept }
    fit.params.coef.forEach((b, j) => {
      coefs[j]?.push(b / (scaleFlat[j] ?? 1))
    })
    intercepts.push(fit.params.intercept)
    deviance.push(item(family.deviance(y, mu, w)))
    df.push(fit.params.coef.filter((b) => b !== 0).length)
  }
  return { alphas, coefs, intercepts, deviance, df, nullDeviance, alphaMax }
}

/** Options of {@link cvGlmPath}. */
export interface CvGlmPathOptions extends GlmPathOptions {
  /** The number of folds (default 5), shuffled by the key. */
  readonly folds?: number
  /** The splitter, instead of `folds`. */
  readonly cv?: Splitter
  /** Randomness of the shuffle (default `key(0)`). */
  readonly key?: Key
}

/** The cross-validated deviance along a GLM path. */
export interface CvGlmPath {
  readonly alphas: readonly number[]
  /** The mean held-out deviance per unit weight over the folds, at each penalty. */
  readonly cvMean: readonly number[]
  /** Its standard error over the folds. */
  readonly cvSe: readonly number[]
  /** The penalty with the lowest cross-validated deviance. */
  readonly best: number
  /** The largest penalty within one standard error of the best. */
  readonly oneSe: number
  readonly bestIndex: number
  readonly oneSeIndex: number
  /** The path on the full data, which the grid and the chosen penalties refer to. */
  readonly path: GlmPath
  readonly curve: CrossValidationCurve
}

/**
 * Cross-validate a GLM path by held-out deviance (glmnet's `cv.glmnet`): the penalty grid comes from the full data, each
 * fold's path is fitted on its training rows over that grid, and scored by the deviance per unit weight on its test
 * rows (with their offsets). Returns the best penalty and the largest one within one standard error of it.
 *
 * @param data - Features, targets, optional weights and offset.
 * @param options - The options of {@link glmPath}, `folds` (or a `cv` splitter) and `key`.
 * @returns The means and standard errors of the held-out deviance, the chosen penalties and the full-data path.
 * @throws OmaiError `value` when the splitter gives no folds.
 * @index function Cross-validated deviance along a GLM elastic-net path; best and one-standard-error penalties.
 * @example
 * ```ts
 * import { cvGlmPath } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 24 }, (_, i) => [Math.sin(i), Math.cos(2 * i), i / 12])
 * const y = x.map((r, i) => Math.round(2 * Math.exp(0.6 * (r[0] ?? 0)) + (i % 4)))
 * const cv = cvGlmPath({ x, y }, { family: 'poisson', nAlphas: 6, folds: 3, key: key(1) })
 * cv.cvMean.length // => 6
 * cv.oneSe >= cv.best // => true
 * ```
 */
export function cvGlmPath(data: LearnData, options: CvGlmPathOptions): CvGlmPath {
  return traceGrid(
    'cvGlmPath',
    options,
    {
      alpha: { description: 'the penalty at this point of the path' },
      cvMean: { description: 'mean held-out deviance at this penalty', direction: 'lower', quantity: 'objective' },
      cvSe: { description: 'standard error of the held-out deviance over the folds', direction: 'lower' },
    },
    () => crossValidateGlmPath(data, options),
    (cv) => ({ alpha: cv.alphas, cvMean: cv.cvMean, cvSe: cv.cvSe }),
  )
}

/** The cross-validation itself, without the tape. */
function crossValidateGlmPath(data: LearnData, options: CvGlmPathOptions): CvGlmPath {
  const who = 'cvGlmPath'
  const path = fitGlmPath(data, options)
  const design = designOf(data, who, { offset: true })
  const { family, link } = familyOf(
    linearModelDefaults({
      family: options.family,
      ...(options.link === undefined ? {} : { link: options.link }),
      ...(options.power === undefined ? {} : { power: options.power }),
      ...(options.nbAlpha === undefined ? {} : { nbAlpha: options.nbAlpha }),
    }),
  )
  const splitter = options.cv ?? kFold(options.folds ?? 5, { shuffle: true })
  const folds = splitIndices(splitter, { n: design.x.n }, resolveKey(options, 'crossValidateGlmPath'))
  if (folds.length === 0) throw new OmaiError('value', `${who}: the splitter gave no folds`)
  const scores = path.alphas.map(() => [] as number[])
  for (const fold of folds) {
    const train = takeData(data, fold.train)
    const test = takeData(data, fold.test)
    const trained = fitGlmPath(train, { ...options, alphas: path.alphas })
    const testDesign = designOf(test, who, { offset: true })
    const yTest = vectorTensor(testDesign.y)
    const wTest = vectorTensor(testDesign.w)
    const xTest = matrixTensor(testDesign.x.data, testDesign.x.n, testDesign.x.d)
    // eta[m, a]: every held-out row at every penalty, from the coefficients [d, a] and the intercepts [a].
    const eta = add(
      matmul(xTest, matrixTensor(trained.coefs.flat(), testDesign.x.d, path.alphas.length)),
      vectorTensor(trained.intercepts),
    )
    const withOffset =
      testDesign.offset === undefined ? eta : add(eta, matrixTensor(testDesign.offset, testDesign.x.n, 1))
    const mu = link.inverse(withOffset) as Tensor
    const weight = item(sum(wTest))
    path.alphas.forEach((_, i) => {
      const column = take(mu, [i], 1) as Tensor
      scores[i]?.push(item(family.deviance(yTest, reshape(column, [testDesign.x.n]), wTest)) / weight)
    })
  }
  const curve = curveOf('alpha', path.alphas, scores, false, { penalty: true, scoreName: 'held-out deviance' })
  const bestIndex = Math.max(0, path.alphas.indexOf(curve.best ?? Number.NaN))
  const oneSeIndex = Math.max(0, path.alphas.indexOf(curve.oneStandardError ?? Number.NaN))
  return {
    alphas: path.alphas,
    cvMean: [...curve.meanScores],
    cvSe: [...curve.standardErrors],
    best: curve.best ?? path.alphas[0] ?? 0,
    oneSe: curve.oneStandardError ?? path.alphas[0] ?? 0,
    bestIndex,
    oneSeIndex,
    path,
    curve,
  }
}
