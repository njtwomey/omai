/**
 * Model criticism and comparison, ArviZ style: WAIC and Pareto-smoothed importance-sampling leave-one-out
 * cross-validation (PSIS-LOO) as estimates of out-of-sample predictive accuracy, the deviance information criterion
 * (DIC, with p_D and p_V), posterior predictive checks of a test statistic, and model comparison by elpd with stacking,
 * pseudo-BMA and pseudo-BMA+ (Bayesian bootstrap) weights.
 */

import { logSumExpOf, OmaiError } from '../base/index.ts'
import { lbfgs } from '../optim/index.ts'
import { dirichlet, type Key } from '../random/index.ts'
import { paretoSmoothedWeights } from '../sampling/index.ts'
import {
  add,
  arange,
  asTensor,
  concat,
  div,
  exp,
  item,
  log,
  logsumexp,
  matmul,
  max,
  mul,
  neg,
  ones,
  primalOf,
  softmax,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import type { RunOptions } from '../trace/index.ts'

/** An estimate of the expected log pointwise predictive density (elpd), with its parts. */
export interface ElpdEstimate {
  /** How it was estimated: `lfo` is `validation`'s leave-future-out, over forecast origins. */
  readonly method: 'waic' | 'loo' | 'lfo'
  /** The estimated elpd (higher is better). */
  readonly elpd: number
  /** Its standard error, sqrt(N var(pointwise)) with the n - 1 denominator (as ArviZ). */
  readonly se: number
  /** The effective number of parameters (p_waic or p_loo). */
  readonly p: number
  /** The log pointwise predictive density on the training data. */
  readonly lppd: number
  readonly pointwise: Float64Array
  /** PSIS-LOO only: the Pareto k of each observation's importance weights. */
  readonly paretoK?: Float64Array
  /** Whether some diagnostic flags the estimate as unreliable (WAIC variances above 0.4, or k above the threshold). */
  readonly warning: boolean
  readonly observations: number
  readonly draws: number
}

function matrix(logLik: TensorLike): { readonly S: number; readonly N: number; readonly values: Value } {
  const t = primalOf(asTensor(logLik))
  if (t.shape.length !== 2) throw new OmaiError('shape', 'criticism: log-likelihoods must be [draws, observations]')
  const S = t.shape[0] ?? 0
  const N = t.shape[1] ?? 0
  if (S < 2) throw new OmaiError('value', 'criticism: need at least two draws')
  return { S, N, values: t }
}

/** sqrt(n var(pointwise)): ArviZ uses ddof 1 for elpd standard errors and ddof 0 for those of differences. */
function seOf(pointwise: Float64Array, ddof: number): number {
  const n = pointwise.length
  if (n <= ddof) return 0
  const x = asTensor(pointwise)
  const mean = div(sum(x), n)
  const v = item(div(sum(square(sub(x, mean))), n - ddof))
  return Math.sqrt(n * v)
}

/**
 * The widely applicable information criterion (Watanabe 2010), in ArviZ's elpd form: elpd_waic = lppd - p_waic with
 * lppd_i = log mean_s p(y_i | theta_s) and p_waic_i = var_s log p(y_i | theta_s), summed over observations.
 *
 * @param logLik - Pointwise log-likelihoods `[draws, observations]` (see `pointwiseLogLikelihood`).
 * @returns The estimate; `warning` when some p_waic_i exceeds 0.4.
 * @throws OmaiError with code `shape` for a non-matrix input, or `value` for fewer than two draws.
 * @concept model-comparison
 * @example
 * ```ts
 * import { waic } from 'omai-engine/probprog'
 * // Two draws with identical log-likelihoods: no variance, so elpd = lppd.
 * waic([[-1, -2], [-1, -2]]).elpd // => -3
 * ```
 */
export function waic(logLik: TensorLike): ElpdEstimate {
  const m = matrix(logLik)
  // Per observation (column): the log mean likelihood and the variance of the log likelihood over the draws.
  const l = sub(logsumexp(m.values, 0), Math.log(m.S))
  const centred = sub(m.values, div(sum(m.values, 0), m.S))
  const v = div(sum(square(centred), 0), m.S - 1)
  const lppd = item(sum(l))
  const p = item(sum(v))
  const warning = toFlat(v).some((x) => x > 0.4)
  const pointwise = Float64Array.from(toFlat(sub(l, v)))
  return {
    method: 'waic',
    elpd: lppd - p,
    se: seOf(pointwise, 1),
    p,
    lppd,
    pointwise,
    warning,
    observations: m.N,
    draws: m.S,
  }
}

/**
 * Pareto-smoothed importance-sampling leave-one-out cross-validation (Vehtari, Gelman and Gabry 2017; ArviZ's `loo`):
 * for each observation, the importance ratios 1 / p(y_i | theta_s) are Pareto-smoothed (`sampling`'s PSIS) and
 * elpd_loo_i = log sum_s w_is p(y_i | theta_s). Each observation's Pareto k diagnoses its estimate.
 *
 * @param logLik - Pointwise log-likelihoods `[draws, observations]`.
 * @param options - The relative efficiency of the draws (default 1) and the k threshold (default min(1 - 1 / log10 S,
 *   0.7), as ArviZ).
 * @returns The estimate with per-observation Pareto k; `warning` when some k exceeds the threshold.
 * @throws OmaiError with code `shape` for a non-matrix input, or `value` for fewer than 25 draws.
 * @concept model-comparison
 * @example
 * ```ts
 * import { psisLoo } from 'omai-engine/probprog'
 * import { key, normal } from 'omai-engine/random'
 * import { reshape } from 'omai-engine/tensor'
 * const ll = reshape(normal(key(0), [400], { loc: -1, scale: 0.1 }), [200, 2])
 * psisLoo(ll).warning // => false
 * ```
 */
export function psisLoo(
  logLik: TensorLike,
  options: { readonly rEff?: number; readonly kThreshold?: number } = {},
): ElpdEstimate {
  const m = matrix(logLik)
  const threshold = options.kThreshold ?? Math.min(1 - 1 / Math.log10(m.S), 0.7)
  const lppd = item(sum(sub(logsumexp(m.values, 0), Math.log(m.S))))
  const smoothed = toFlat(arange(m.N)).map((i) => {
    const c = take(m.values, i, 1)
    const ps = paretoSmoothedWeights(
      Float64Array.from(toFlat(neg(c))),
      options.rEff === undefined ? {} : { rEff: options.rEff },
    )
    return { elpd: item(logsumexp(add(c, ps.logWeights))), k: ps.paretoK }
  })
  const pointwise = Float64Array.from(toFlat(tensor(smoothed.map((r) => r.elpd))))
  const paretoK = Float64Array.from(toFlat(tensor(smoothed.map((r) => r.k))))
  const elpd = item(sum(asTensor(pointwise)))
  return {
    method: 'loo',
    elpd,
    se: seOf(pointwise, 1),
    p: lppd - elpd,
    lppd,
    pointwise,
    paretoK,
    warning: paretoK.some((k) => k > threshold),
    observations: m.N,
    draws: m.S,
  }
}

/** The result of {@link posteriorPredictiveCheck}. */
export interface PredictiveCheck {
  /** The statistic on the observed data. */
  readonly observed: number
  /** The statistic on each replicated data set. */
  readonly replicated: Float64Array
  /** P(T(y_rep) >= T(y)): values near 0 or 1 flag misfit. */
  readonly pValue: number
}

/**
 * A posterior predictive check (Gelman, Meng and Stern 1996): a test statistic on the observed data against its
 * distribution over replicated data sets, with the posterior predictive p-value.
 *
 * @param observed - The observed data.
 * @param replicated - Replicated data sets `[S, ...shape]` (from `posteriorPredictive`).
 * @param statistic - The test statistic of one data set.
 * @returns The observed statistic, the replicated ones and the p-value.
 * @concept predictive-checks
 * @example
 * ```ts
 * import { posteriorPredictiveCheck } from 'omai-engine/probprog'
 * import { item, max, tensor } from 'omai-engine/tensor'
 * posteriorPredictiveCheck(tensor([0, 1]), tensor([[0, 2], [0, 0.5]]), (x) => item(max(x))).pValue // => 0.5
 * ```
 */
export function posteriorPredictiveCheck(
  observed: TensorLike,
  replicated: TensorLike,
  statistic: (data: Tensor) => number,
): PredictiveCheck {
  const y = primalOf(asTensor(observed))
  const rep = primalOf(asTensor(replicated))
  const S = rep.shape[0] ?? 0
  const _shape = rep.shape.slice(1)
  const t0 = statistic(y)
  const ts = Float64Array.from({ length: S }, (_, s) => statistic(take(rep, s, 0) as Tensor))
  const pValue = ts.reduce((a, t) => a + (t >= t0 ? 1 : 0), 0) / Math.max(1, S)
  return { observed: t0, replicated: ts, pValue }
}

/**
 * Stacking weights of predictive distributions (Yao, Vehtari, Simpson and Gelman 2018; ArviZ's `compare` with
 * `method='stacking'`): the weights on the simplex maximising sum_i log sum_k w_k exp(elpd_ik) of the models'
 * pointwise LOO densities, found by L-BFGS on a softmax parameterisation.
 *
 * @param pointwise - Each model's pointwise elpd (all of the same length).
 * @param run - Where the L-BFGS solve is recorded (`tracer`, `policy`, `parent`); nowhere by default.
 * @returns The weights (summing to one).
 * @throws OmaiError with code `value` for no models, unequal lengths, or a log density that is NaN or +Infinity.
 * @concept model-comparison
 * @example
 * ```ts
 * import { stackingWeights } from 'omai-engine/probprog'
 * // The second model predicts every point better: it takes all the weight.
 * stackingWeights([[-2, -2, -2], [-1, -1, -1]]).map((w) => Math.round(w * 1e4) / 1e4) // => [0, 1]
 * ```
 */
export function stackingWeights(
  pointwise: readonly ArrayLike<number>[],
  run: Partial<Pick<RunOptions, 'tracer' | 'policy' | 'parent'>> = {},
): number[] {
  const K = pointwise.length
  if (K === 0) throw new OmaiError('value', 'stackingWeights: no models')
  const N = pointwise[0]?.length ?? 0
  if (pointwise.some((p) => p.length !== N)) throw new OmaiError('value', 'stackingWeights: unequal lengths')
  if (K === 1) return [1]
  // exp(elpd_ik - max_k elpd_ik): the shift cancels in the argmax.
  const elpds = stack(pointwise.map((p) => tensor(Array.from(p))))
  if (toFlat(elpds).some((v) => Number.isNaN(v) || v === Number.POSITIVE_INFINITY))
    throw new OmaiError('value', 'stackingWeights: a log density is NaN or +Infinity')
  const E = transpose(exp(sub(elpds, max(elpds, 0, true))))
  const objective = (z: Value): Value => {
    const w = softmax(concat([z, tensor([0])]), 0)
    return neg(sum(log(matmul(E, w))))
  }
  const r = lbfgs(objective, Float64Array.from(toFlat(zeros([K - 1]))), {
    ...run,
    maxIterations: 1000,
    gradTol: 1e-12,
  })
  const z = toFlat(primalOf(asTensor(r.x as Value)))
  const w = toFlat(primalOf(softmax(concat([tensor(z), tensor([0])]), 0)))
  return w
}

/**
 * Pseudo-BMA weights: exp(elpd_k) normalised (Yao et al. 2018), without the Bayesian bootstrap.
 *
 * @param elpds - Each model's elpd.
 * @returns The weights.
 * @concept model-comparison
 * @example
 * ```ts
 * import { pseudoBmaWeights } from 'omai-engine/probprog'
 * pseudoBmaWeights([0, Math.log(3)]) // => [0.25, 0.75]
 * ```
 */
export function pseudoBmaWeights(elpds: readonly number[]): number[] {
  const z = logSumExpOf(elpds)
  return toFlat(exp(sub(asTensor(elpds), z)))
}

/** The deviance information criterion and its parts ({@link dic}). */
export interface DicEstimate {
  /** DIC = D(theta_bar) + 2 p_D, the mean deviance plus p_D (lower is better). */
  readonly dic: number
  /** The effective number of parameters of Spiegelhalter et al.: mean deviance minus the deviance at the posterior mean. */
  readonly pD: number
  /** Gelman's alternative: half the posterior variance of the deviance (2 var log p, with the n - 1 denominator). */
  readonly pV: number
  /** DIC with p_V in place of p_D: D(theta_bar) + 2 p_V. */
  readonly dicV: number
  /** The posterior mean of the deviance -2 log p(y | theta). */
  readonly meanDeviance: number
  /** The deviance at the posterior mean of the parameters. */
  readonly devianceAtMean: number
}

/**
 * The deviance information criterion (Spiegelhalter, Best, Carlin and van der Linde 2002) from posterior draws: with
 * the deviance `D(theta) = -2 log p(y | theta)`, `p_D = mean_s D(theta_s) - D(theta_bar)` and `DIC = D(theta_bar) + 2 p_D`;
 * also Gelman's `p_V = var_s D(theta_s) / 2` and the DIC that uses it (Gelman et al., Bayesian Data Analysis, 7.2).
 *
 * @param logLik - The log-likelihood of the data at each draw: `[draws]`, or pointwise `[draws, observations]` (summed).
 * @param logLikAtMean - The log-likelihood at the posterior mean of the parameters: a number, or pointwise (summed).
 * @returns DIC, p_D, p_V and the deviances.
 * @throws OmaiError with code `value` for fewer than two draws.
 * @concept model-comparison
 * @index function Deviance information criterion with p_D and p_V.
 * @example
 * ```ts
 * import { dic } from 'omai-engine/probprog'
 * // Deviances 4 and 6 (log-likelihoods -2 and -3), and 4.5 at the posterior mean: p_D = 0.5.
 * dic([-2, -3], -2.25) // => { dic: 5.5, pD: 0.5, pV: 1, dicV: 6.5, meanDeviance: 5, devianceAtMean: 4.5 }
 * ```
 */
export function dic(logLik: TensorLike, logLikAtMean: number | TensorLike): DicEstimate {
  const t = primalOf(asTensor(logLik))
  const totals = t.shape.length === 2 ? sum(t, 1) : t
  const S = totals.shape[0] ?? 0
  if (t.shape.length > 2 || S < 2) throw new OmaiError('value', 'dic: needs at least two draws of the log-likelihood')
  const deviance = mul(totals, -2)
  const meanDeviance = item(div(sum(deviance), S))
  const devianceAtMean = -2 * (typeof logLikAtMean === 'number' ? logLikAtMean : item(sum(asTensor(logLikAtMean))))
  const variance = item(div(sum(square(sub(deviance, meanDeviance))), S - 1))
  const pD = meanDeviance - devianceAtMean
  const pV = variance / 2
  return { dic: devianceAtMean + 2 * pD, pD, pV, dicV: devianceAtMean + 2 * pV, meanDeviance, devianceAtMean }
}

/** Options of {@link pseudoBmaPlusWeights}. */
export interface PseudoBmaPlusOptions {
  readonly key: Key
  /** The Bayesian bootstrap replicates (default 1000, as ArviZ). */
  readonly replicates?: number
}

/**
 * Pseudo-BMA+ weights (Yao, Vehtari, Simpson and Gelman 2018; ArviZ's `compare` with `method='BB-pseudo-BMA'`): the
 * pseudo-BMA weights averaged over Bayesian bootstrap replicates of the observations, which accounts for the
 * uncertainty of the elpd estimates and keeps weights away from 0 and 1 when the models are close. In replicate b, with
 * `alpha ~ Dirichlet(1, ..., 1)` over the n observations, `z_bk = n sum_i alpha_i elpd_ik` and the weights are
 * `softmax(z_b)`. The numbers differ from ArviZ's, whose random generator differs.
 *
 * @param pointwise - Each model's pointwise elpd (all of the same length).
 * @param options - The key and the number of replicates.
 * @returns The weights (summing to one), the standard deviation of each model's `z` over the replicates and each model's
 *   `elpd`, the sum of its pointwise values.
 * @throws OmaiError with code `value` for no models or unequal lengths.
 * @concept model-comparison
 * @example
 * ```ts
 * import { pseudoBmaPlusWeights } from 'omai-engine/probprog'
 * import { key } from 'omai-engine/random'
 * // Two equally good models share the weight.
 * pseudoBmaPlusWeights([[-1, -2, -1], [-1, -2, -1]], { key: key(0) }).weights // => [0.5, 0.5]
 * // Each model's elpd is the sum of its pointwise values.
 * pseudoBmaPlusWeights([[-1, -2, -1], [-1, -1, -1]], { key: key(0) }).elpd // => [-4, -3]
 * ```
 */
export function pseudoBmaPlusWeights(
  pointwise: readonly ArrayLike<number>[],
  options: PseudoBmaPlusOptions,
): { readonly weights: number[]; readonly se: number[]; readonly elpd: number[] } {
  const K = pointwise.length
  if (K === 0) throw new OmaiError('value', 'pseudoBmaPlusWeights: no models')
  const N = pointwise[0]?.length ?? 0
  if (N === 0 || pointwise.some((p) => p.length !== N))
    throw new OmaiError('value', 'pseudoBmaPlusWeights: the models need pointwise elpds of one non-zero length')
  const B = options.replicates ?? 1000
  // [N, K] pointwise elpds; alpha [B, N] Dirichlet(1) weights of the observations; z [B, K].
  const elpds = transpose(stack(pointwise.map((p) => tensor(Array.from(p)))))
  const alpha = dirichlet(options.key, ones([N]), B)
  const z = mul(matmul(alpha, elpds), N)
  const weights = div(sum(softmax(z, 1), 0), B)
  const mean = div(sum(z, 0), B)
  const se = sqrt(div(sum(square(sub(z, mean)), 0), B))
  return { weights: toFlat(weights), se: toFlat(se), elpd: toFlat(sum(elpds, 0)) }
}

/** One row of {@link compareModels}. */
export interface ComparisonRow {
  readonly name: string
  readonly rank: number
  readonly elpd: number
  readonly p: number
  /** This model's elpd minus the best model's (0 for the best, negative otherwise, as ArviZ 1.x). */
  readonly elpdDiff: number
  readonly se: number
  /** The standard error of the difference to the best model, from the pointwise differences. */
  readonly dse: number
  readonly weight: number
  readonly warning: boolean
}

/**
 * Compare models by their elpd estimates (ArviZ's `compare`): ranked by elpd, with differences to the best model and
 * their standard errors from the pointwise differences, and stacking (default) or pseudo-BMA weights.
 *
 * @param estimates - Each model's estimate by name (all WAIC or all LOO, on the same observations).
 * @param options - The weighting method.
 * @returns One row per model, best first.
 * @throws OmaiError with code `value` when the estimates mix methods or observation counts.
 * @concept model-comparison
 * @example
 * ```ts
 * import { compareModels, waic } from 'omai-engine/probprog'
 * const a = waic([[-1, -1], [-1, -1]])
 * const b = waic([[-2, -1], [-2, -1]])
 * compareModels({ a, b }).map((r) => [r.name, r.elpdDiff]) // => [['a', 0], ['b', -1]]
 * ```
 */
export function compareModels(
  estimates: Readonly<Record<string, ElpdEstimate>>,
  options: { readonly method?: 'stacking' | 'pseudoBma' } = {},
): ComparisonRow[] {
  const names = Object.keys(estimates)
  const list = names.map((n) => estimates[n] as ElpdEstimate)
  if (list.length === 0) throw new OmaiError('value', 'compareModels: no models')
  if (new Set(list.map((e) => e.method)).size > 1 || new Set(list.map((e) => e.observations)).size > 1)
    throw new OmaiError('value', 'compareModels: estimates must share the method and the observations')
  const weights =
    options.method === 'pseudoBma'
      ? pseudoBmaWeights(list.map((e) => e.elpd))
      : stackingWeights(list.map((e) => e.pointwise))
  const order = names.map((_, i) => i).sort((a, b) => (list[b]?.elpd ?? 0) - (list[a]?.elpd ?? 0))
  const best = list[order[0] ?? 0] as ElpdEstimate
  return order.map((i, rank) => {
    const e = list[i] as ElpdEstimate
    const diff = Float64Array.from(toFlat(sub(asTensor(best.pointwise), asTensor(e.pointwise))))
    return {
      name: names[i] ?? '',
      rank,
      elpd: e.elpd,
      p: e.p,
      elpdDiff: e.elpd - best.elpd,
      se: e.se,
      dse: rank === 0 ? 0 : seOf(diff, 0),
      weight: weights[i] ?? 0,
      warning: e.warning,
    }
  })
}
