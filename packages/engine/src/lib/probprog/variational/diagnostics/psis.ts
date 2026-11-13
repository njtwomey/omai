/**
 * The Pareto k-hat of a fitted guide (Yao, Vehtari, Simpson and Gelman 2018, "Yes, but did it work?"): the guide is used as the
 * proposal of importance sampling for the posterior, and the shape k of the generalised Pareto fit to the tail of the importance
 * ratios says how far the guide is from the posterior. Below 0.5 the ratios have a finite variance and the guide is a good
 * approximation; between 0.5 and 0.7 it is usable with care; above 0.7 it is not a reliable approximation. The importance
 * ESS and the importance-corrected means and standard deviations of the latents (Pareto-smoothed weights) come with it.
 */

import { OmaiError } from '../../../base/index.ts'
import { importanceEss, paretoSmoothedWeights } from '../../../sampling/index.ts'
import {
  abs,
  asTensor,
  exp,
  expandDims,
  isfinite,
  max,
  mean,
  min,
  mul,
  primalOf,
  reshape,
  square,
  std,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  where,
} from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import { type GuideDrawOptions, guideRatios, scalarOf } from './guide-ratios.ts'

/** A log importance ratio this large (in nats) means a fit that blew up, whatever the weights' tail says. */
const ABSURD_LOG_RATIO = 1e8

/** How the Pareto k-hat reads: `good` below 0.5, `ok` up to 0.7, `bad` above (the guide is not a reliable approximation). */
export type KhatLevel = 'good' | 'ok' | 'bad'

/** The thresholds of the k-hat (Yao et al. 2018): below `good` the guide is close, below `ok` it is usable, above it is not reliable. */
export const khatThresholds = { good: 0.5, ok: 0.7 } as const

/**
 * The standard reading of a Pareto k-hat: `good` below 0.5, `ok` from 0.5 to 0.7, `bad` above 0.7 (and for NaN: a fit that
 * could not be made is not a good one).
 *
 * @param khat - The k-hat.
 * @returns The level.
 * @concept variational-inference
 * @example
 * ```ts
 * import { khatLevel } from 'omai-engine/probprog/variational'
 * [0.2, 0.6, 0.9, Number.NaN].map(khatLevel) // => ['good', 'ok', 'bad', 'bad']
 * ```
 */
export function khatLevel(khat: number): KhatLevel {
  if (khat < khatThresholds.good) return 'good'
  return khat <= khatThresholds.ok ? 'ok' : 'bad'
}

/** One coordinate of a latent: the guide's own mean and sd, the importance-corrected ones, and how far the correction moves them. */
export interface PsisMoment {
  /** The coordinate: the site's name for a scalar, `site[j]` (flat index) otherwise. */
  readonly name: string
  /** The mean and standard deviation of the guide's draws. */
  readonly guideMean: number
  readonly guideSd: number
  /** The mean and standard deviation under the Pareto-smoothed importance weights: the posterior's, if the weights are reliable. */
  readonly mean: number
  readonly sd: number
  /** (mean - guideMean) / sd: how many corrected standard deviations the guide's mean is off. */
  readonly meanShift: number
  /** sd / guideSd: above 1 the guide is too narrow. */
  readonly sdRatio: number
}

/** The result of {@link psisKhat}. */
export interface PsisKhat {
  /** The number of draws of the guide. */
  readonly draws: number
  /** The Pareto k-hat of the importance ratios (`Infinity` when no ratio is finite). */
  readonly khat: number
  /** `good`, `ok` or `bad`: see {@link khatLevel}. */
  readonly level: KhatLevel
  /** Whether k-hat is below min(1 - 1 / log10 draws, 0.7): the sample size the fit has is enough for the importance estimates. */
  readonly reliable: boolean
  /** Kish's effective sample size of the raw importance weights, and of the Pareto-smoothed ones. */
  readonly ess: number
  readonly essPsis: number
  /** `ess` over the number of draws. */
  readonly essFraction: number
  /** The number of largest weights the Pareto fit smoothed. */
  readonly tailLength: number
  /** The draws whose ratio is not a finite number (a draw outside the model's support has ratio -Infinity). */
  readonly nonFinite: number
  /** One sentence on what the level means for the guide. */
  readonly interpretation: string
  /** The importance-corrected moments of each coordinate of each latent site (with `moments: true`, the default). */
  readonly moments?: readonly PsisMoment[]
}

/** Options of {@link psisKhat}. */
export interface PsisKhatOptions<D = void> extends GuideDrawOptions<D> {
  /** Whether to compute the importance-corrected means and standard deviations (default true). */
  readonly moments?: boolean
}

function interpretation(khat: number, level: KhatLevel): string {
  if (level === 'good')
    return 'k-hat is below 0.5: the guide is a close approximation of the posterior and importance-corrected estimates are reliable'
  if (level === 'ok')
    return 'k-hat is between 0.5 and 0.7: the guide is usable, but the importance weights have a heavy tail; read the corrected moments with care'
  return khat >= 1
    ? 'k-hat is at least 1: the importance weights have an infinite mean and the guide is not a reliable approximation of the posterior'
    : 'k-hat is above 0.7: the guide is not a reliable approximation of the posterior'
}

/** The coordinate names of a site's draws `[S, ...shape]`: the site for a scalar, `site[j]` otherwise (as `Posterior.summary`). */
function coordinates(site: string, size: number): string[] {
  return size === 1 ? [site] : Array.from({ length: size }, (_, j) => `${site}[${j}]`)
}

function momentsOf(values: Readonly<Record<string, Tensor>>, logWeights: Tensor): PsisMoment[] {
  const out: PsisMoment[] = []
  const w = expandDims(exp(logWeights), 1)
  for (const [site, x] of Object.entries(values)) {
    const n = x.shape[0] ?? 0
    const cols = reshape(x, [n, -1])
    const size = cols.shape[1] ?? 1
    const m = sum(mul(w, cols), 0)
    const variance = sum(mul(w, square(sub(cols, m))), 0)
    const gm = toFlat(primalOf(mean(cols, 0)))
    const gs = toFlat(primalOf(std(cols, 0)))
    const cm = toFlat(primalOf(m))
    const cs = toFlat(primalOf(variance))
    const names = coordinates(site, size)
    names.forEach((name, j) => {
      const sdj = Math.sqrt(cs[j] ?? Number.NaN)
      out.push({
        name,
        guideMean: gm[j] ?? Number.NaN,
        guideSd: gs[j] ?? Number.NaN,
        mean: cm[j] ?? Number.NaN,
        sd: sdj,
        meanShift: ((cm[j] ?? Number.NaN) - (gm[j] ?? Number.NaN)) / sdj,
        sdRatio: sdj / (gs[j] ?? Number.NaN),
      })
    })
  }
  return out
}

/** The result for ratios that cannot be read as weights (a point mass, no finite ratio, a blown-up fit): k-hat infinite, level bad. */
function unusable(draws: number, nonFinite: number, interpretation: string): PsisKhat {
  return {
    draws,
    khat: Number.POSITIVE_INFINITY,
    level: 'bad',
    reliable: false,
    ess: 0,
    essPsis: 0,
    essFraction: 0,
    tailLength: 0,
    nonFinite,
    interpretation,
  }
}

/**
 * The Pareto k-hat and the importance-corrected moments from log importance ratios already drawn: what {@link psisKhat} does
 * after the draws. Use it to read several diagnostics from one set of draws.
 *
 * @param logRatios - log p(x, z_s) - log q(z_s) at S draws of the guide, `[S]`.
 * @param values - The guide's draws by latent site, `[S, ...shape]` (empty for no moments).
 * @param degenerate - Whether the guide is a point mass (see `GuideRatios`): its ratios are then not weights of anything.
 * @returns The k-hat, the ESS and the corrected moments.
 * @throws OmaiError with code `value` for fewer than 25 ratios.
 * @concept variational-inference
 * @example
 * ```ts
 * import { psisOfRatios } from 'omai-engine/probprog/variational'
 * import { key, normal } from 'omai-engine/random'
 * const r = psisOfRatios(normal(key(0), [500], { scale: 0.3 }).data, {})
 * [r.level, r.draws] // => ['good', 500]
 * ```
 */
export function psisOfRatios(
  logRatios: TensorLike,
  values: Readonly<Record<string, Tensor>>,
  degenerate = false,
): PsisKhat {
  const lr = primalOf(asTensor(logRatios)) as Tensor
  const n = toFlat(lr).length
  if (n < 25) throw new OmaiError('value', 'psisKhat: at least 25 draws are needed')
  const finite = toFlat(lr).filter((v) => Number.isFinite(v)).length
  const nonFinite = n - finite
  const spread = finite === 0 ? Number.NaN : scalarOf(max(lr)) - scalarOf(min(lr))
  if (degenerate)
    return unusable(
      n,
      nonFinite,
      'the guide is a point mass: it has no spread and no density, so there is nothing to weight and no check',
    )
  if (finite === 0)
    return unusable(
      n,
      nonFinite,
      'no draw of the guide has a finite importance ratio: the guide puts no mass where the model has density',
    )
  // Ratios of astronomical size: the guide or the model has left the range where the densities mean anything.
  if (scalarOf(max(where(isfinite(lr), abs(lr), 0))) > ABSURD_LOG_RATIO)
    return unusable(
      n,
      nonFinite,
      `the log importance ratios are beyond ${ABSURD_LOG_RATIO.toExponential(0)} in size: the guide has left the numerical range of the model`,
    )
  // Equal ratios (up to rounding): the guide is the posterior, and the tail has no spread to fit.
  if (spread < 1e-9) {
    const equal =
      Object.keys(values).length === 0 ? undefined : momentsOf(values, sub(mul(lr, 0), Math.log(n)) as Tensor)
    return {
      draws: n,
      khat: 0,
      level: 'good',
      reliable: true,
      ess: n,
      essPsis: n,
      essFraction: 1,
      tailLength: 0,
      nonFinite,
      interpretation: 'the importance ratios are equal: the guide is the posterior',
      ...(equal === undefined ? {} : { moments: equal }),
    }
  }
  let ps: ReturnType<typeof paretoSmoothedWeights>
  try {
    ps = paretoSmoothedWeights(lr)
  } catch {
    return unusable(n, nonFinite, 'the tail of the importance ratios has too few distinct values for a Pareto fit')
  }
  const khat = ps.paretoK
  const level = khatLevel(khat)
  const ess = importanceEss(lr)
  const moments = Object.keys(values).length === 0 ? undefined : momentsOf(values, ps.logWeights)
  return {
    draws: n,
    khat,
    level,
    reliable: khat < Math.min(1 - 1 / Math.log10(n), khatThresholds.ok),
    ess,
    essPsis: importanceEss(ps.logWeights),
    essFraction: ess / n,
    tailLength: ps.tailLength,
    nonFinite,
    interpretation: interpretation(khat, level),
    ...(moments === undefined ? {} : { moments }),
  }
}

/**
 * The Pareto k-hat of a fitted guide (Yao et al. 2018): draw S samples from the guide, weight each by p(x, z) / q(z), fit the
 * tail of the weights with a generalised Pareto distribution and read its shape. Below 0.5 the guide is a good approximation,
 * from 0.5 to 0.7 an acceptable one, above 0.7 it is not reliable. Returns the importance ESS and, by default, the
 * importance-corrected means and standard deviations of every latent coordinate next to the guide's own, which is how a
 * mean-field fit that is too narrow shows (`sdRatio` above 1).
 *
 * @param guide - An automatic guide or a guide written by hand, with parameters in `options.params`.
 * @param model - The model.
 * @param options - The guide's parameters, the key, the number of draws (default 1000) and whether to return the moments.
 * @returns The k-hat, its level and reading, the ESS and the corrected moments.
 * @throws OmaiError with code `value` for fewer than 25 draws.
 * @concept variational-inference
 * @reference Y. Yao, A. Vehtari, D. Simpson and A. Gelman, Yes, but did it work? Evaluating variational inference (ICML 2018).
 * @index function Pareto k-hat of a fitted guide, with the importance ESS and importance-corrected moments.
 * @example
 * ```ts
 * import { autoNormal, observe, psisKhat, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * // The exact posterior of m is N(1, 1/2); the guide at those parameters is the posterior, so k-hat is 0.
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const params = { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 }
 * psisKhat(autoNormal(model), model, { params, key: key(0), draws: 200 }).level // => 'good'
 * ```
 */
export function psisKhat<D = void>(guide: Model<D>, model: Model<D>, options: PsisKhatOptions<D>): PsisKhat {
  const r = guideRatios(guide, model, options)
  return psisOfRatios(r.logRatios, options.moments === false ? {} : r.values, r.degenerate)
}
