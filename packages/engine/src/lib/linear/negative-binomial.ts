/**
 * Regression for overdispersed counts: the negative binomial (NB2) model with its dispersion estimated, and the
 * Cameron-Trivedi regression test that asks whether a Poisson fit leaves overdispersion. The coefficients for a given
 * dispersion come from the GLM core (`fitLinear` with the `negative-binomial` family, so IRLS, an offset and the other
 * solvers are shared), and the dispersion maximises the profile likelihood by Brent's method on its logarithm.
 */

import { OmaiError } from '../base/index.ts'
import type { LinkName } from '../dists/families/index.ts'
import { chi2, families } from '../dists/index.ts'
import {
  type ExplainedValue,
  type Fitted,
  type LearnData,
  type NoChannels,
  type ObservableDirectEstimator,
  observableExplained,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { minimizeScalar } from '../optim/index.ts'
import { bool, dict, type SpaceValue } from '../space/index.ts'
import { item, type TensorLike, toVector } from '../tensor/index.ts'
import {
  GLM_FIT,
  type GlmAnswers,
  type GlmFitChannels,
  LINEAR_PREDICT,
  type LinearPredictChannels,
} from './channels.ts'
import { designPredictor, vectorTensor } from './design.ts'
import { olsSummary } from './inference.ts'
import {
  familyOf,
  fitLinear,
  glmChain,
  glmStepWriter,
  type LinearFit,
  type LinearModelHyper,
  type LinearModelParams,
  type LinearModelVerbs,
  linearModelDefaults,
  linearVerbs,
  type PredictOptions,
  writeFitDiagnostics,
} from './model.ts'
import type { LinearSolver } from './solvers.ts'

/** Hyperparameters of {@link negativeBinomialRegression}. */
export interface NegativeBinomialHyper {
  /** The dispersion alpha of Var(y) = mu + alpha mu^2: a number to fix it, or `'mle'` (default) to estimate it. */
  readonly alpha: number | 'mle'
  /** The link (default `'log'`). */
  readonly link: LinkName
  readonly fitIntercept: boolean
  /** The solver for the coefficients at a given dispersion (default `'auto'`: IRLS). */
  readonly solver: LinearSolver | SpaceValue
  readonly maxIterations: number
  readonly tol?: number
  /** The range searched for the dispersion when it is estimated (default 1e-4 to 20). */
  readonly alphaBounds: readonly [number, number]
}

/** Parameters of a fitted negative binomial regression. */
export type NegativeBinomialParams = LinearModelParams & {
  /** The dispersion, estimated or the given one. */
  readonly alpha: number
  /** Its standard error from the curvature of the profile log-likelihood (estimated dispersion only). */
  readonly alphaSe?: number
  /** The log-likelihood at the fit. */
  readonly logLik: number
  /** Akaike's criterion, counting the dispersion as a parameter when it is estimated. */
  readonly aic: number
  /** The likelihood-ratio test of Poisson (alpha = 0) against this model, with the boundary correction. */
  readonly lrPoisson: { readonly statistic: number; readonly p: number }
}

/** A fitted negative binomial regression. */
export type FittedNegativeBinomial = Fitted<NegativeBinomialParams> & LinearModelVerbs

/** A negative binomial regression on the direct observable surface. */
export type NegativeBinomialEstimator = ObservableDirectEstimator<
  NegativeBinomialHyper,
  ExplainedValue<NegativeBinomialParams, LinearModelVerbs>,
  GlmAnswers,
  GlmFitChannels,
  LinearPredictChannels,
  NoChannels,
  NoChannels,
  PredictOptions
>

/**
 * A negative binomial (NB2) regression for overdispersed counts: log mu = x beta + b + offset with Var(y) = mu + alpha mu^2.
 * The coefficients at a dispersion are the IRLS (or any `solver`) fit of the GLM core; with `alpha: 'mle'` the
 * dispersion maximises the profile likelihood over its logarithm, its standard error comes from the curvature of the
 * profile (the Schur complement of the information, as the full Hessian gives), and the model is tested against
 * Poisson by the likelihood ratio (a half chi-square on one degree of freedom, since alpha = 0 is on the boundary).
 * An offset (log exposure) goes in `data.offset`. The coefficient table is conditional on the dispersion, as
 * `MASS::glm.nb`'s.
 *
 * @param hyper - `alpha` (number or `'mle'`), `link`, `fitIntercept`, `solver`, `maxIterations`, `tol`, `alphaBounds`.
 * @returns The estimator.
 * @index estimator Negative binomial regression with estimated dispersion, offset and a Poisson likelihood-ratio test.
 * @example
 * ```ts
 * import { negativeBinomialRegression } from 'omai-engine/linear'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const y = [0, 3, 1, 9, 2, 14, 1, 20]
 * const f = negativeBinomialRegression().fit({ x, y })
 * f.params.alpha > 0.2 // => true
 * f.params.lrPoisson.p < 0.05 // => true
 * ```
 */
export function negativeBinomialRegression(hyper: Partial<NegativeBinomialHyper> = {}): NegativeBinomialEstimator {
  checkOptions('negative-binomial-regression', hyper, {
    alpha: 'any',
    link: ['identity', 'sqrt', 'log', 'logit', 'probit', 'cloglog', 'loglog', 'cauchit', 'inverse', 'inverseSquared'],
    fitIntercept: 'boolean',
    solver: 'any',
    maxIterations: 'number',
    tol: 'number',
    alphaBounds: 'any',
  })
  const who = 'negativeBinomialRegression'
  const glm = (h: NegativeBinomialHyper, alpha: number): LinearModelHyper =>
    linearModelDefaults({ family: 'negative-binomial', link: h.link, nbAlpha: alpha })
  return observableExplained<
    NegativeBinomialHyper,
    NegativeBinomialParams,
    LinearModelVerbs,
    GlmAnswers,
    GlmFitChannels,
    LinearPredictChannels,
    PredictOptions
  >({
    name: 'negative-binomial-regression',
    kind: 'regressor',
    defaults: {
      alpha: hyper.alpha ?? 'mle',
      link: hyper.link ?? 'log',
      fitIntercept: hyper.fitIntercept ?? true,
      solver: hyper.solver ?? 'auto',
      maxIterations: hyper.maxIterations ?? 1000,
      ...(hyper.tol === undefined ? {} : { tol: hyper.tol }),
      alphaBounds: hyper.alphaBounds ?? [1e-4, 20],
    },
    channels: { fit: GLM_FIT, predict: LINEAR_PREDICT },
    hyperSpace: (h) => dict({ fitIntercept: bool({ default: h.fitIntercept }) }),
    fit: (data, h, _options, report) => {
      const f = fitNegativeBinomial(data, h, glmStepWriter(report))
      f.history.forEach((value, t) => {
        report.at(t)('solver/objective', () => value)
      })
      writeFitDiagnostics(report, f.fit, f.fitted)
      return { params: f.params, exposition: [f.table] }
    },
    chain: (p, h) => glmChain(p, glm(h, p.alpha), who),
    verbs: (p, h, chain) => linearVerbs(p, glm(h, p.alpha), who, chain),
  })
}

/** The fit of {@link negativeBinomialRegression}: the GLM fit at the final dispersion and the parameters. */
function fitNegativeBinomial(
  data: LearnData,
  h: NegativeBinomialHyper,
  onStep: ReturnType<typeof glmStepWriter>,
): {
  readonly params: NegativeBinomialParams
  readonly table: LinearFit['table']
  /** The objective of the fit at the final dispersion, per iteration of its solver. */
  readonly history: readonly number[]
  /** The fit at the final dispersion, and its configuration, for its diagnostics. */
  readonly fit: LinearFit
  readonly fitted: LinearModelHyper
} {
  const who = 'negativeBinomialRegression'
  const [lo, hi] = h.alphaBounds
  if (h.alpha !== 'mle' && !(h.alpha > 0))
    throw new OmaiError('value', `${who}: alpha must be positive or 'mle', got ${h.alpha}`)
  if (!(lo > 0 && hi > lo)) throw new OmaiError('value', `${who}: alphaBounds must satisfy 0 < low < high`)
  const shared = {
    link: h.link,
    alpha: 0,
    fitIntercept: h.fitIntercept,
    solver: h.solver,
    maxIterations: h.maxIterations,
    ...(h.tol === undefined ? {} : { tol: h.tol }),
  } as const
  let warm: { readonly coef: number[]; readonly intercept: number } | undefined
  // `watched` is the last fit alone, at the dispersion reported: the search over alpha records nothing.
  const fitAt = (alpha: number, watched?: typeof onStep): LinearFit => {
    const hyper = linearModelDefaults({ ...shared, family: 'negative-binomial', nbAlpha: alpha })
    const options = { ...(warm === undefined ? {} : { start: warm }), ...(watched ? { onStep: watched } : {}) }
    const fit = fitLinear(data, hyper, options, who)
    warm = { coef: fit.params.coef, intercept: fit.params.intercept }
    return fit
  }
  const logLikOf = (fit: LinearFit, alpha: number): number => {
    const { link } = familyOf(linearModelDefaults({ ...shared, family: 'negative-binomial', nbAlpha: alpha }))
    const mu = link.inverse(vectorTensor(designPredictor(fit.design, fit.params.coef, fit.params.intercept)))
    return item(
      families.negativeBinomial(alpha).logLikelihood(vectorTensor(fit.design.y), mu, 1, vectorTensor(fit.design.w)),
    )
  }
  const profile = (logAlpha: number): number => {
    const alpha = Math.exp(logAlpha)
    return logLikOf(fitAt(alpha), alpha)
  }
  let alpha: number
  let alphaSe: number | undefined
  if (h.alpha === 'mle') {
    const best = minimizeScalar((la: number) => -profile(la), { bounds: [Math.log(lo), Math.log(hi)] })
    alpha = Math.exp(best.x)
    const interior = best.x > Math.log(lo) + 1e-3 && best.x < Math.log(hi) - 1e-3
    if (interior) {
      // The curvature of the profile log-likelihood in log alpha, then the delta method to alpha.
      const step = 0.05
      const curvature = (profile(best.x + step) - 2 * profile(best.x) + profile(best.x - step)) / (step * step)
      if (curvature < 0) alphaSe = alpha / Math.sqrt(-curvature)
    }
  } else alpha = h.alpha
  const fit = fitAt(alpha, onStep)
  const logLik = logLikOf(fit, alpha)
  const poisson = fitLinear(
    data,
    linearModelDefaults({ ...shared, family: 'poisson' }),
    { start: { coef: fit.params.coef, intercept: fit.params.intercept } },
    who,
  )
  const { link } = familyOf(linearModelDefaults({ ...shared, family: 'poisson' }))
  const muP = link.inverse(vectorTensor(designPredictor(poisson.design, poisson.params.coef, poisson.params.intercept)))
  const logLikPoisson = item(
    families.poisson().logLikelihood(vectorTensor(poisson.design.y), muP, 1, vectorTensor(poisson.design.w)),
  )
  const statistic = Math.max(0, 2 * (logLik - logLikPoisson))
  const parameters = fit.params.coef.length + (h.fitIntercept ? 1 : 0) + (h.alpha === 'mle' ? 1 : 0)
  return {
    params: {
      ...fit.params,
      alpha,
      ...(alphaSe === undefined ? {} : { alphaSe }),
      logLik,
      aic: 2 * parameters - 2 * logLik,
      lrPoisson: { statistic, p: statistic > 0 ? 0.5 * item(chi2(1).sf(statistic)) : 1 },
    },
    table: fit.table,
    history: fit.solution.history,
    fit,
    fitted: linearModelDefaults({ ...shared, family: 'negative-binomial', nbAlpha: alpha }),
  }
}

/** The alternative of {@link overdispersionTest}: variance mu + alpha mu^2 (`nb2`) or mu (1 + alpha) (`nb1`). */
export type OverdispersionAlternative = 'nb2' | 'nb1'

/** The result of {@link overdispersionTest}. */
export interface OverdispersionTest {
  /** The estimated alpha of the alternative. */
  readonly alpha: number
  /** Its standard error from the auxiliary regression. */
  readonly se: number
  /** The t statistic of the auxiliary regression (n - 1 degrees of freedom). */
  readonly statistic: number
  /** The one-sided p-value of alpha > 0. */
  readonly p: number
  readonly alternative: OverdispersionAlternative
}

/**
 * Cameron and Trivedi's regression test for overdispersion of a count fit: under Var(y) = mu + alpha g(mu) the variable
 * ((y - mu)^2 - y) / mu has mean alpha g(mu) / mu, so its least-squares regression without an intercept on mu (for
 * `nb2`, g = mu^2) or on 1 (for `nb1`, g = mu) estimates alpha, and the t statistic tests alpha = 0 against alpha > 0.
 *
 * @param y - The observed counts.
 * @param mu - The fitted means of a Poisson model (positive).
 * @param options - `alternative`, `'nb2'` (default) or `'nb1'`.
 * @returns alpha, its standard error, the statistic and the one-sided p-value.
 * @throws OmaiError `shape` when y and mu differ in length, `value` for a non-positive mean.
 * @index function Cameron-Trivedi test for overdispersion of a count fit.
 * @example
 * ```ts
 * import { overdispersionTest } from 'omai-engine/linear'
 * const r = overdispersionTest([0, 1, 0, 9, 1, 12, 0, 8], [3, 3, 3, 3, 3, 5, 5, 5])
 * r.alpha > 0 // => true
 * r.p < 0.1 // => true
 * ```
 */
export function overdispersionTest(
  y: TensorLike,
  mu: TensorLike,
  options: { readonly alternative?: OverdispersionAlternative } = {},
): OverdispersionTest {
  const alternative = options.alternative ?? 'nb2'
  const counts = toVector(y, 'overdispersionTest: y')
  const means = toVector(mu, 'overdispersionTest: mu')
  if (counts.length !== means.length)
    throw new OmaiError('shape', `overdispersionTest: ${counts.length} counts for ${means.length} means`)
  if (means.some((m) => !(m > 0))) throw new OmaiError('value', 'overdispersionTest: the fitted means must be positive')
  const z = counts.map((v, i) => ((v - (means[i] ?? 1)) ** 2 - v) / (means[i] ?? 1))
  const regressor = alternative === 'nb2' ? means : means.map(() => 1)
  const table = olsSummary({ x: regressor.map((v) => [v]), y: z }, { fitIntercept: false }).table
  const alpha = table.estimates[0] ?? Number.NaN
  const se = table.standardErrors?.[0] ?? Number.NaN
  const statistic = alpha / se
  const twoSided = table.pValues?.[0] ?? Number.NaN
  return { alpha, se, statistic, p: statistic > 0 ? twoSided / 2 : 1 - twoSided / 2, alternative }
}
