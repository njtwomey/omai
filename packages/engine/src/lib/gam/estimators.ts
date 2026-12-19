/**
 * Generalised additive models as estimators on the iterative base: `gam` for a numeric response of any exponential
 * family, `gamClassifier` for binary labels (binomial, logit). The fit is {@link gamAlgorithm}, one penalised IRLS
 * iteration per step, so a session shows the smoothing parameters and effective degrees of freedom settling and
 * `fittedAt(t)` is the model at any iteration. A fitted model predicts the mean, the linear predictor and each term's
 * partial effect, gives pointwise standard errors from the Bayesian posterior covariance, and reports the effective
 * degrees of freedom per term, the scale, the deviance and the AIC.
 */

import { OmaiError } from '../base/index.ts'
import { binomial } from '../dists/families/index.ts'
import type { Distribution } from '../dists/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  encodeLabels,
  type LearnData,
  matrixView,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { accuracyScore, r2Score } from '../metrics/index.ts'
import { dgemm } from '../numerics/linalg/index.ts'
import { glmSolvers } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { fromStorage, item, primalOf, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Algorithm, defineContract, derived, type Steps, steps } from '../trace/index.ts'
import { GAM_FIT, GAM_PREDICT, type GamFitChannels, type GamPredictChannels } from './channels.ts'
import {
  type DerivativeOptions,
  predictTermsSe,
  smoothDerivative,
  smoothDifference,
  type TermPredictions,
} from './derivatives.ts'
import {
  type Band,
  type BandOptions,
  fitContext,
  type GamFitContext,
  type GamSummary,
  gamSummary,
  predictionBand,
  sampleCoefficients,
  simulateCurves,
  termBand,
} from './inference.ts'
import { gamOuterAlgorithm } from './outer.ts'
import { posteriorCovariance } from './penalised.ts'
import {
  GAM_DEFAULTS,
  type GamHyper,
  type GamProblem,
  type GamState,
  gamAlgorithm,
  gamProblem,
  gamSolution,
} from './pirls.ts'
import { buildDesign, evaluateDesign, type GamDesign } from './terms.ts'

/** The fitted parameters of a generalised additive model: plain JSON. */
export type GamParams = {
  readonly coef: number[]
  /** The log smoothing parameters, one per penalty. */
  readonly logLambda: number[]
  readonly scale: number
  readonly deviance: number
  /** The total effective degrees of freedom. */
  readonly edf: number
  /** The effective degrees of freedom of each term, in the order of the terms. */
  readonly edfTerms: number[]
  readonly labels: string[]
  /** The Bayesian posterior covariance of the coefficients `[p][p]` (scaled). */
  readonly covariance: number[][]
  /** The training covariates, response, prior weights: the design is rebuilt from them. */
  readonly xFit: number[][]
  readonly yFit: number[]
  readonly weights: number[]
  /** The class labels of a classifier (empty for a regressor). */
  readonly classes: number[]
}

/** What a fitted generalised additive model offers. */
export interface GamVerbs {
  /** The predicted mean `[m]`; for a classifier the label. */
  readonly predict: (x: TensorLike) => Tensor
  /** The linear predictor `[m]`. */
  readonly linearPredictor: (x: TensorLike) => Tensor
  /** The partial effect of every term at new rows `[m, terms]` (the intercept excluded). */
  readonly predictTerms: (x: TensorLike) => Tensor
  /** The standard error of the linear predictor `[m]`, from the Bayesian posterior covariance. */
  readonly standardErrors: (x: TensorLike) => Tensor
  /** The response distribution at the predicted means and the scale. */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** Class probabilities `[m, 2]` (classifier only). */
  readonly predictProba?: (x: TensorLike) => Tensor
  /** The linear predictor of the positive class (classifier only). */
  readonly decisionFunction?: (x: TensorLike) => Tensor
  readonly classes?: readonly number[]
  readonly score: (data: LearnData) => number
  /** The summary table: per-term tests (Wood's reference test for smooths), the scale and deviance explained. */
  readonly summary: () => GamSummary
  /** The credible band of a term's partial effect at new rows (pointwise, or simultaneous by simulation). */
  readonly termBand: (term: number, x: TensorLike, options?: BandOptions) => Band
  /** The partial effect of every term with standard errors, with terms left out (`exclude`). */
  readonly predictTermsSe: (
    x: TensorLike,
    options?: BandOptions & { readonly exclude?: readonly number[]; readonly intercept?: boolean },
  ) => TermPredictions
  /** The derivative of a smooth of one covariate, with a credible band. */
  readonly smoothDerivative: (term: number, at: ArrayLike<number>, options?: DerivativeOptions) => Band
  /** The difference between two smooths of one covariate (levels of a by-variable), with a credible band. */
  readonly smoothDifference: (a: number, b: number, at: ArrayLike<number>, options?: BandOptions) => Band
  /** The credible band of the linear predictor or (on the response scale) the mean at new rows. */
  readonly predictionBand: (x: TensorLike, options?: BandOptions) => Band
  /** Draws of the coefficients from their Gaussian posterior approximation `[count, p]`. */
  readonly sampleCoefficients: (count: number, key: Key) => Float64Array
  /** Draws of a fitted curve (a term's effect, the predictor or the mean) at new rows `[count, m]`. */
  readonly simulateCurves: (
    x: TensorLike,
    count: number,
    key: Key,
    options?: { readonly term?: number; readonly scale?: 'link' | 'response' },
  ) => Float64Array
  readonly nFeaturesIn: number
  readonly coef: readonly number[]
  readonly edf: number
  readonly edfTerms: Readonly<Record<string, number>>
  /** The smoothing parameters `lambda`, one per penalty. */
  readonly smoothingParameters: readonly number[]
  readonly scale: number
  readonly deviance: number
  /** `-2 loglik + 2 (edf + 1 if the scale is estimated)`. */
  readonly aic: number
}

const WHO = 'gam'

/** The design matrix at some rows. */
type Rows = { readonly X: Float64Array; readonly n: number }

interface Prepared {
  readonly problem: GamProblem
  readonly classes: number[]
}

function prepare(data: LearnData, h: GamHyper, kind: 'regressor' | 'classifier'): Prepared {
  if (kind === 'regressor') return { problem: gamProblem(data.x, data.y ?? [], h, data.weights), classes: [] }
  const { classes, codes } = encodeLabels(data.y ?? [], WHO)
  if (classes.length !== 2)
    throw new OmaiError('value', `${WHO}: the classifier is binary, got ${classes.length} classes`)
  return { problem: gamProblem(data.x, Array.from(codes), h, data.weights), classes: [...classes] }
}

/** A fitted model: its design, its link and the pieces a prediction is made of. */
function fittedGam(p: GamParams, h: GamHyper) {
  const design: GamDesign = buildDesign(p.xFit, h.terms)
  const pCols = design.p
  const link = h.link ?? h.family.defaultLink
  const coef = Float64Array.from(p.coef)
  const V = Float64Array.from(p.covariance.flat())
  const rowsOf = (x: TensorLike): Rows => evaluateDesign(design, x)
  const score = ({ X, n }: Rows): Tensor<'float64'> =>
    fromStorage(dgemm(X, coef, n, pCols, 1), [n], 'float64') as Tensor<'float64'>
  const meanOf = (eta: Tensor): Tensor<'float64'> => primalOf(link.inverse(eta)) as Tensor<'float64'>
  const labelsOf = (mu: Tensor): Tensor<'float64'> =>
    fromStorage(
      Float64Array.from(toFlat(mu), (v) => p.classes[v > 0.5 ? 1 : 0] ?? Number.NaN),
      [...mu.shape],
      'float64',
    ) as Tensor<'float64'>
  const terms = ({ X, n }: Rows): Tensor<'float64'> => {
    const k = design.terms.length
    const out = new Float64Array(n * k)
    design.terms.forEach((t, j) => {
      for (let i = 0; i < n; i++) {
        let s = 0
        for (let c = 0; c < t.width; c++) s += (X[i * pCols + t.offset + c] ?? 0) * (coef[t.offset + c] ?? 0)
        out[i * k + j] = s
      }
    })
    return fromStorage(out, [n, k], 'float64') as Tensor<'float64'>
  }
  const errors = ({ X, n }: Rows): Tensor<'float64'> => {
    const vx = dgemm(X, V, n, pCols, pCols)
    return fromStorage(
      Float64Array.from({ length: n }, (_, i) => {
        let s = 0
        for (let j = 0; j < pCols; j++) s += (vx[i * pCols + j] ?? 0) * (X[i * pCols + j] ?? 0)
        return Math.sqrt(Math.max(s, 0))
      }),
      [n],
      'float64',
    ) as Tensor<'float64'>
  }
  return { design, rowsOf, score, meanOf, labelsOf, terms, errors }
}

/** A prediction as steps: the design at the query rows, the linear predictor, then the mean and what follows from it. */
function gamSteps(model: ReturnType<typeof fittedGam>, x: TensorLike, step: Steps) {
  const rows = step('design', () => model.rowsOf(x))
  const eta = step('eta', () => model.score(rows()))
  const mean = step('mean', () => model.meanOf(eta()))
  const channels = {
    'query/contributions': step('contributions', () => model.terms(rows())),
    'query/score': step('score', () => eta()),
    'query/std': step('std', () => model.errors(rows())),
  }
  return { mean, channels }
}

function regressorChain(p: GamParams, h: GamHyper): Chain<RegressorAnswers, GamPredictChannels> {
  const model = fittedGam(p, h)
  return (x, step) => {
    const { mean, channels } = gamSteps(model, x, step)
    return { answers: { predicted: step('predicted', () => mean()) }, channels }
  }
}

function classifierChain(p: GamParams, h: GamHyper): Chain<ClassifierAnswers, GamPredictChannels> {
  const model = fittedGam(p, h)
  return (x, step) => {
    const { mean, channels } = gamSteps(model, x, step)
    return {
      answers: {
        predicted: step('predicted', () => model.labelsOf(mean())),
        proba: step('proba', () => {
          const mu = toFlat(mean())
          return fromStorage(Float64Array.from(mu.flatMap((v) => [1 - v, v])), [mu.length, 2], 'float64')
        }),
      },
      channels,
    }
  }
}

type GamChain<A> = (x: TensorLike) => PredictChain<A, GamPredictChannels>

function verbsOf(
  p: GamParams,
  h: GamHyper,
  kind: 'regressor' | 'classifier',
  chain?: GamChain<RegressorAnswers> | GamChain<ClassifierAnswers>,
): GamVerbs {
  const { design, rowsOf, score, meanOf } = fittedGam(p, h)
  const built =
    kind === 'classifier'
      ? undefined
      : ((chain ?? ((x) => regressorChain(p, h)(x, steps()))) as GamChain<RegressorAnswers>)
  const classified =
    kind === 'classifier'
      ? ((chain ?? ((x) => classifierChain(p, h)(x, steps()))) as GamChain<ClassifierAnswers>)
      : undefined
  const read = (built ?? classified) as GamChain<RegressorAnswers>
  const linearPredictor = (x: TensorLike): Tensor => read(x).channels['query/score']()
  const mean = (x: TensorLike): Tensor => meanOf(score(rowsOf(x)))
  const predict = (x: TensorLike): Tensor => read(x).answers.predicted()
  const fitted = fromStorage(Float64Array.from(p.yFit), [p.yFit.length], 'float64')
  const trainMu = (): Tensor => mean(p.xFit)
  const logLik = item(
    h.family.logLikelihood(
      fitted,
      trainMu(),
      p.scale,
      fromStorage(Float64Array.from(p.weights), [p.weights.length], 'float64'),
    ),
  )
  const scaleEstimated = h.scale === undefined && !['binomial', 'poisson', 'negativeBinomial'].includes(h.family.name)
  let context: GamFitContext | undefined
  const ctx = (): GamFitContext => {
    if (context === undefined) {
      const problem = gamProblem(p.xFit, p.yFit, h, p.weights)
      const eta = Array.from(toFlat(linearPredictor(p.xFit)))
      const state: GamState = {
        iteration: 0,
        beta: p.coef,
        eta,
        logLambda: p.logLambda,
        deviance: p.deviance,
        penalisedDeviance: p.deviance,
        edf: p.edf,
        edfTerms: p.edfTerms,
        criterion: Number.NaN,
        scale: p.scale,
        converged: true,
      }
      context = fitContext(problem, state)
    }
    return context
  }
  const base: GamVerbs = {
    summary: () => gamSummary(ctx()),
    predictTermsSe: (x, options) => predictTermsSe(ctx(), x, options),
    smoothDerivative: (term, at, options) => smoothDerivative(ctx(), term, at, options),
    smoothDifference: (a, b, at, options) => smoothDifference(ctx(), a, b, at, options),
    termBand: (term, x, options) => termBand(ctx(), term, x, options),
    predictionBand: (x, options) => predictionBand(ctx(), x, options),
    sampleCoefficients: (count, key) => sampleCoefficients(ctx(), count, key),
    simulateCurves: (x, count, key, options) => simulateCurves(ctx(), x, count, key, options),
    predict,
    linearPredictor,
    predictTerms: (x) => read(x).channels['query/contributions'](),
    standardErrors: (x) => read(x).channels['query/std'](),
    predictDistribution: (x) => h.family.distribution(mean(x), p.scale),
    score: (data) =>
      kind === 'classifier'
        ? accuracyScore(data.y ?? [], predict(data.x)).estimate.value
        : r2Score(data.y ?? [], predict(data.x)).estimate.value,
    nFeaturesIn: design.nFeatures,
    coef: p.coef,
    edf: p.edf,
    edfTerms: Object.fromEntries(p.labels.map((label, j) => [label, p.edfTerms[j] ?? 0])),
    smoothingParameters: p.logLambda.map(Math.exp),
    scale: p.scale,
    deviance: p.deviance,
    aic: -2 * logLik + 2 * (p.edf + (scaleEstimated ? 1 : 0)),
  }
  if (classified === undefined) return base
  return {
    ...base,
    classes: p.classes,
    predictProba: (x) => classified(x).answers.proba(),
    decisionFunction: linearPredictor,
  }
}

// The fitted parameters of a state: the penalised solution at its smoothing parameters, with the data they were fitted to.
function paramsOf(kind: 'regressor' | 'classifier', s: GamState, data: LearnData, h: GamHyper): GamParams {
  const { problem, classes } = prepare(data, h, kind)
  const { solution, scale } = gamSolution(problem, s)
  const cov = posteriorCovariance(solution, problem.design.p, scale)
  const m = matrixView(data.x, WHO)
  const p = problem.design.p
  return {
    coef: s.beta,
    logLambda: s.logLambda,
    scale,
    deviance: s.deviance,
    edf: s.edf,
    edfTerms: s.edfTerms,
    labels: problem.design.terms.map((t) => t.label),
    covariance: Array.from({ length: p }, (_, i) => Array.from(cov.subarray(i * p, (i + 1) * p))),
    xFit: Array.from({ length: m.n }, (_, i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))),
    yFit: Array.from(problem.y),
    weights: Array.from(problem.prior),
    classes,
  }
}

// What the two estimators share: everything but what they answer about new rows.
function particular<A>(
  kind: 'regressor' | 'classifier',
  chain: (p: GamParams, h: GamHyper) => Chain<A, GamPredictChannels>,
) {
  const defaults: GamHyper = kind === 'classifier' ? { ...GAM_DEFAULTS, family: binomial() } : GAM_DEFAULTS
  return {
    name: kind === 'classifier' ? 'gam/classifier' : 'gam/regressor',
    kind,
    defaults,
    hyperSpace: (h: GamHyper) =>
      dict({
        method: choice(['reml', 'ml', 'gcv', 'ubre', 'fixed'], { default: h.method, label: 'smoothing selection' }),
        iteration: choice(['performance', 'outer'], { default: h.iteration, label: 'smoothing iteration' }),
        gamma: real(Math.min(0.5, h.gamma), Math.max(3, h.gamma), {
          default: h.gamma,
          label: 'degrees of freedom inflation',
        }),
        solver: glmSolvers.space,
      }),
    algorithm: (data: LearnData, h: GamHyper, key: Key): Algorithm<GamState> => {
      const { problem } = prepare(data, h, kind)
      return h.iteration === 'outer' ? gamOuterAlgorithm(problem, h, key) : gamAlgorithm(problem, h, key)
    },
    maxSteps: (h: GamHyper) => h.maxIterations,
    contract: (data: LearnData, h: GamHyper) =>
      defineContract({
        'model/band': derived<GamState>({
          description:
            'the fitted mean with its credible band (link scale), at this step: `{ fit, lower, upper }`, at the training rows or at the rows `x` of the arguments (a grid, for a smooth drawing)',
          cost: 'dear',
          compute: (s, args) => {
            const rows = (args as { readonly x?: number[][] } | null | undefined)?.x ?? data.x
            const band = verbsOf(paramsOf(kind, s, data, h), h, kind).predictionBand(rows)
            return { fit: Array.from(band.fit), lower: Array.from(band.lower), upper: Array.from(band.upper) }
          },
        }),
      }),
    params: (s: GamState, data: LearnData, h: GamHyper): GamParams => paramsOf(kind, s, data, h),
    paramsPlaceholder: undefined,
    channels: { fit: GAM_FIT, predict: GAM_PREDICT },
    chain,
    verbs: (p: GamParams, h: GamHyper, read: (x: TensorLike) => PredictChain<A, GamPredictChannels>): GamVerbs =>
      verbsOf(p, h, kind, read as unknown as GamChain<RegressorAnswers>),
  }
}

/**
 * A generalised additive model for a numeric response (mgcv's `gam`, pyGAM's `GAM`): an exponential-family response
 * whose link is a sum of smooth terms (`s`, `te`, `ti`), parametric terms (`linear`, `factor`) and an intercept, fitted
 * by penalised IRLS with the smoothing parameters chosen by REML (default), GCV or UBRE. Terms default to one cubic
 * regression spline per column.
 *
 * @concept generalized-additive-models
 * @reference S. N. Wood, Generalized Additive Models: An Introduction with R (2nd ed., 2017).
 * @index estimator Generalised additive model with penalised smooth terms.
 * @example
 * ```ts
 * import { gam, s } from 'omai-engine/gam'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 39])
 * const y = x.map((r) => Math.sin(6 * (r[0] ?? 0)))
 * const fitted = gam({ terms: [s(0, { k: 8 })] }).fit({ x, y })
 * fitted.score({ x, y }) > 0.99 // => true
 * ```
 */
export const gam: EstimatorFactory<
  ObservableEstimator<
    GamHyper,
    GamState,
    GamParams,
    GamVerbs,
    string,
    RegressorAnswers,
    GamFitChannels,
    GamPredictChannels
  >
> = estimatorFactory(
  observable<GamHyper, GamState, GamParams, GamVerbs, string, RegressorAnswers, GamFitChannels, GamPredictChannels>(
    particular('regressor', regressorChain),
  ),
  {
    terms: 'any',
    family: 'any',
    link: 'any',
    method: ['fixed', 'gcv', 'ubre', 'reml', 'ml'],
    iteration: ['performance', 'outer'],
    sp: 'any',
    gamma: 'number',
    scale: 'number',
    maxIterations: 'number',
    tol: 'number',
    solver: 'any',
  },
)

/**
 * A generalised additive model for two classes (the binomial family with the logit link): smooth effects of the
 * covariates on the log odds. The labels are the two distinct values of `y`.
 *
 * @concept generalized-additive-models
 * @index estimator Generalised additive model for two classes.
 * @example
 * ```ts
 * import { gamClassifier, s } from 'omai-engine/gam'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 39])
 * const y = x.map((r) => ((r[0] ?? 0) > 0.5 ? 1 : 0))
 * gamClassifier({ terms: [s(0, { k: 5 })], method: 'gcv' }).fit({ x, y }).classes // => [0, 1]
 * ```
 */
export const gamClassifier: EstimatorFactory<
  ObservableEstimator<
    GamHyper,
    GamState,
    GamParams,
    GamVerbs,
    string,
    ClassifierAnswers,
    GamFitChannels,
    GamPredictChannels
  >
> = estimatorFactory(
  observable<GamHyper, GamState, GamParams, GamVerbs, string, ClassifierAnswers, GamFitChannels, GamPredictChannels>(
    particular('classifier', classifierChain),
  ),
  {
    terms: 'any',
    family: 'any',
    link: 'any',
    method: ['fixed', 'gcv', 'ubre', 'reml', 'ml'],
    iteration: ['performance', 'outer'],
    sp: 'any',
    gamma: 'number',
    scale: 'number',
    maxIterations: 'number',
    tol: 'number',
    solver: 'any',
  },
)
