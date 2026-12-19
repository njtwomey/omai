/**
 * Acquisitions beyond the closed forms of `bayesian.ts`, all for minimised objectives: the confidence parameter of
 * GP-UCB on Srinivas et al.'s schedule, max-value entropy search with Gumbel samples of the minimum (Wang and Jegelka
 * 2017), the expected improvement of a batch of points by Monte Carlo with common random numbers (multi-point
 * expected improvement), and the exact expected hypervolume improvement of a point for two objectives (Emmerich et
 * al.).
 */

import { OmaiError } from '../base/index.ts'
import { choleskyJitter, solveTriangular } from '../numerics/linalg/index.ts'
import { brentq } from '../numerics/roots/index.ts'
import { logNdtr, ndtr, normalPdf } from '../numerics/special/index.ts'
import { type Key, normal, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  diagonal,
  div,
  exp,
  full,
  log,
  matmul,
  maximum,
  mean as meanAlong,
  min,
  minimum,
  mul,
  neg,
  reshape,
  sliceAxis,
  sqrt,
  std as stdOf,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  toMatrix,
  toVector,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'

const LOG_LOG_2 = Math.log(Math.log(2))
const GUMBEL_SPREAD = Math.log(Math.log(4)) - Math.log(Math.log(4 / 3))
const TINY = 1e-300

/**
 * The confidence parameter of GP-UCB at iteration t for a finite set of candidates (Srinivas et al. 2010, Theorem 1):
 * beta_t = 2 log(|D| t^2 pi^2 / (6 delta)), so that the bounds mu +- sqrt(beta_t) sigma hold at every iteration with
 * probability at least 1 - delta. The bound of a minimised objective is mu - sqrt(beta_t) sigma, so the `kappa` to
 * give `lowerConfidenceBound` is sqrt(beta_t).
 *
 * @param t - The iteration, from 1.
 * @param options - The number of candidates |D| and the confidence delta (default 0.1).
 * @returns beta_t.
 * @throws OmaiError with code `value` for t below 1, no candidates or delta outside (0, 1).
 * @concept bayesian-optimisation
 * @reference Srinivas, Krause, Kakade and Seeger (2010), Gaussian process optimization in the bandit setting: no regret
 *   and experimental design, ICML.
 * @example
 * ```ts
 * import { ucbBeta } from 'omai-engine/tune'
 * ucbBeta(1, { candidates: 100, delta: 0.1 }).toFixed(4) // => '14.8109'
 * ```
 */
export function ucbBeta(t: number, options: { readonly candidates: number; readonly delta?: number }): number {
  const delta = options.delta ?? 0.1
  if (!(t >= 1)) throw new OmaiError('value', `ucbBeta: the iteration must be at least 1, got ${t}`)
  if (!(options.candidates >= 1)) throw new OmaiError('value', 'ucbBeta: need at least one candidate')
  if (!(delta > 0 && delta < 1)) throw new OmaiError('value', `ucbBeta: delta must lie in (0, 1), got ${delta}`)
  return 2 * Math.log((options.candidates * t * t * Math.PI * Math.PI) / (6 * delta))
}

/** The log probability that every candidate lies above z, sum_i log Phi((mu_i - z) / sigma_i). */
function logAbove(m: Value, s: Value, z: number): number {
  return toFlat(sum(logNdtr(div(sub(m, z), s))))[0] ?? 0
}

/**
 * The Gumbel approximation of the distribution of the minimum of a function whose values at the candidates are
 * independent Gaussians: P(min > z) = prod_i Phi((mu_i - z) / sigma_i), with the location and scale of a Gumbel for
 * minima matched to its quartiles (found by Brent's method).
 */
function minimumGumbel(m: Value, s: Value): { readonly location: number; readonly scale: number } {
  const mu = toFlat(m)
  const sd = toFlat(s)
  const lo = mu.reduce((a, v, i) => Math.min(a, v - 8 * (sd[i] ?? 0)), Number.POSITIVE_INFINITY)
  const hi = mu.reduce((a, v, i) => Math.min(a, v + 3 * (sd[i] ?? 0)), Number.POSITIVE_INFINITY)
  // The r quantile of the minimum: P(min > z) = 1 - r.
  const quantile = (r: number): number =>
    brentq((z) => logAbove(m, s, z) - Math.log(1 - r), lo - 1e-9 * Math.abs(lo), hi, { xtol: 1e-12 }).root
  const [q1, q2, q3] = [quantile(0.25), quantile(0.5), quantile(0.75)]
  const scale = (q3 - q1) / GUMBEL_SPREAD
  return { location: q2 - scale * LOG_LOG_2, scale }
}

/** Options of {@link maxValueSamples}. */
export interface MaxValueSampleOptions {
  /** How many samples. */
  readonly count: number
  readonly key: Key
  /** The best value observed: samples above it are cut to it (the minimum is no larger than an observed value). */
  readonly best?: number
}

/**
 * Samples of the minimum value f* of a function from its Gaussian predictions at a set of candidates, as max-value
 * entropy search draws them (Wang and Jegelka 2017): the distribution of the minimum, prod_i Phi((mu_i - z) / sigma_i)
 * for P(f* > z), approximated by a Gumbel for minima whose quartiles are matched to it, and sampled by inverting its
 * distribution function at uniform draws (f* = location + scale log(-log u)).
 *
 * @param mean - Predicted means at the candidates.
 * @param std - Predicted standard deviations at the candidates (positive).
 * @param options - The number of samples, the key and the best observed value.
 * @returns The samples.
 * @throws OmaiError with code `value` for a count below 1 or no candidates.
 * @concept bayesian-optimisation
 * @reference Wang and Jegelka (2017), Max-value entropy search for efficient Bayesian optimization, ICML.
 * @example
 * ```ts
 * import { maxValueSamples } from 'omai-engine/tune'
 * import { key } from 'omai-engine/random'
 * const draws = maxValueSamples([0, 1, 2], [1, 1, 1], { count: 5, key: key(0) })
 * draws.length // => 5
 * ```
 */
export function maxValueSamples(mean: TensorLike, std: TensorLike, options: MaxValueSampleOptions): number[] {
  if (!(options.count >= 1)) throw new OmaiError('value', 'maxValueSamples: count must be at least 1')
  const m = reshape(asTensor(mean), [-1])
  if ((m as Tensor).shape[0] === 0) throw new OmaiError('value', 'maxValueSamples: no candidates')
  const s = maximum(reshape(asTensor(std), [-1]), TINY)
  const { location, scale } = minimumGumbel(m, s)
  const u = uniform(options.key, [options.count])
  const draws = add(location, mul(log(neg(log(u))), scale))
  const capped = options.best === undefined ? draws : minimum(draws, options.best)
  return toFlat(capped)
}

/** Options of {@link maxValueEntropySearch}. */
export interface MaxValueEntropyOptions {
  /** Samples of the minimum f*, or how many to draw with {@link maxValueSamples} from the predictions themselves. */
  readonly samples: number | readonly number[]
  /** The key of the draws (needed when `samples` is a count). */
  readonly key?: Key
  /** The best value observed (caps the drawn samples). */
  readonly best?: number
}

/**
 * Max-value entropy search for a minimised objective (Wang and Jegelka 2017): the expected reduction of the entropy of
 * the minimum value f* from observing the function at a point, approximated with samples of f*:
 * mean over samples of gamma phi(gamma) / (2 Phi(gamma)) - log Phi(gamma), gamma = (mu - f*) / sigma. Larger is more
 * informative. When `samples` is a count, the samples are drawn by {@link maxValueSamples} from the same predictions
 * (so the predictions should cover the candidates, a grid or a random set).
 *
 * @param mean - Predicted means.
 * @param std - Predicted standard deviations (positive).
 * @param options - The samples of f* (or their count, with a key) and the best observed value.
 * @returns The acquisition at each point.
 * @throws OmaiError with code `value` for a count with no key, or no samples.
 * @concept bayesian-optimisation
 * @reference Wang and Jegelka (2017), Max-value entropy search for efficient Bayesian optimization, ICML.
 * @example
 * ```ts
 * import { maxValueEntropySearch } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * const [near, far] = toFlat(maxValueEntropySearch([0, 3], [1, 1], { samples: [-0.5, -1] }))
 * (near ?? 0) > (far ?? 0) // => true
 * ```
 */
export function maxValueEntropySearch(mean: TensorLike, std: TensorLike, options: MaxValueEntropyOptions): Value {
  const m = reshape(asTensor(mean), [-1, 1])
  const s = maximum(reshape(asTensor(std), [-1, 1]), TINY)
  let samples: readonly number[]
  if (typeof options.samples === 'number') {
    if (options.key === undefined) throw new OmaiError('value', 'maxValueEntropySearch: a count of samples needs a key')
    samples = maxValueSamples(m, s, {
      count: options.samples,
      key: options.key,
      ...(options.best === undefined ? {} : { best: options.best }),
    })
  } else samples = options.samples
  if (samples.length === 0) throw new OmaiError('value', 'maxValueEntropySearch: no samples of the minimum')
  const gamma = div(sub(m, reshape(asTensor(samples), [1, -1])), s)
  const logCdf = logNdtr(gamma)
  // phi / Phi as a ratio of logarithms, finite far in the lower tail.
  const mills = exp(sub(log(normalPdf(gamma)), logCdf))
  return meanAlong(sub(mul(mul(gamma, mills), 0.5), logCdf), 1)
}

/** Options of {@link multiPointExpectedImprovement}. */
export interface MultiPointOptions {
  /**
   * Standard normal draws [S, q] to use (common random numbers given explicitly), or how many to draw from `key`
   * (default 1024).
   */
  readonly samples?: number | TensorLike
  /** The key of the draws: the same key gives the same draws, so batches compared under one key share them. */
  readonly key?: Key
}

/**
 * The expected improvement of a batch of q points evaluated together (multi-point or q-EI, Ginsbourger et al. 2010),
 * E[max(best - min_j Y_j, 0)] for the joint Gaussian prediction Y ~ N(mean, cov) of a minimised objective, by Monte
 * Carlo: Y = mean + L z with L the Cholesky factor of cov and z standard normal draws, the same draws for the same key
 * (common random numbers, so the difference between two batches has far less noise than either estimate). For q = 1 it
 * estimates the closed-form expected improvement.
 *
 * @param mean - The predicted means of the q points.
 * @param cov - Their predicted covariance, [q, q].
 * @param best - The best (smallest) value so far.
 * @param options - The draws (or their number) and the key.
 * @returns The estimate and its Monte Carlo standard error.
 * @throws OmaiError with code `value` when the draws do not have q columns or a count has no key.
 * @concept bayesian-optimisation
 * @reference Ginsbourger, Le Riche and Carraro (2010), Kriging is well-suited to parallelize optimization.
 * @example
 * ```ts
 * import { multiPointExpectedImprovement } from 'omai-engine/tune'
 * import { key } from 'omai-engine/random'
 * const { value } = multiPointExpectedImprovement([0, 0], [[1, 0], [0, 1]], 0, { samples: 4000, key: key(0) })
 * value > 0.399 // => true
 * ```
 */
export function multiPointExpectedImprovement(
  mean: TensorLike,
  cov: TensorLike,
  best: number,
  options: MultiPointOptions = {},
): { readonly value: number; readonly se: number } {
  const m = reshape(asTensor(mean), [1, -1])
  const q = (m as Tensor).shape[1] ?? 0
  const given = options.samples
  let z: Value
  if (given === undefined || typeof given === 'number') {
    if (options.key === undefined) throw new OmaiError('value', 'multiPointExpectedImprovement: draws need a key')
    z = normal(options.key, [given ?? 1024, q])
  } else z = asTensor(given)
  const shape = (z as Tensor).shape
  if (shape.length !== 2 || shape[1] !== q)
    throw new OmaiError('value', `multiPointExpectedImprovement: the draws must be [S, ${q}]`)
  const l = choleskyJitter(cov).l
  const y = add(m, matmul(z, transpose(l)))
  const improvement = maximum(sub(best, min(y, 1)), 0)
  const n = shape[0] ?? 1
  const value = toFlat(meanAlong(improvement))[0] ?? 0
  const se = n > 1 ? (toFlat(stdOf(improvement, undefined, { ddof: 1 }))[0] ?? 0) / Math.sqrt(n) : Number.NaN
  return { value, se }
}

/**
 * Expected improvement of a positive objective whose logarithm is predicted: for Y = exp(Z), Z ~ N(mean, std^2),
 * E[max(best - Y, 0)] = best Phi(v) - exp(mean + std^2 / 2) Phi(v - std) with v = (log best - mean) / std. It is
 * SMAC's criterion for run times and other costs that span orders of magnitude, modelled on the log scale.
 *
 * @param mean - The predicted means of log y.
 * @param std - Their standard deviations (positive).
 * @param best - The best (smallest) value so far, on the scale of y (positive).
 * @returns EI, on the scale of y.
 * @throws OmaiError with code `value` when `best` is not positive.
 * @concept bayesian-optimisation
 * @reference Hutter, Hoos, Leyton-Brown and Murphy (2009), An experimental investigation of model-based parameter
 *   optimisation: SPO and beyond.
 * @example
 * ```ts
 * import { expectedImprovementLogNormal } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(expectedImprovementLogNormal([0], [1], 1)) // => [0.238422]
 * ```
 */
export function expectedImprovementLogNormal(mean: TensorLike, std: TensorLike, best: number): Value {
  if (!(best > 0)) throw new OmaiError('value', 'expectedImprovementLogNormal: the best value must be positive')
  const v = div(sub(Math.log(best), mean), std)
  return sub(mul(best, ndtr(v)), mul(exp(add(mean, mul(mul(std, std), 0.5))), ndtr(sub(v, std))))
}

/**
 * Multi-point expected improvement of the chosen points together with each further candidate, for every candidate at
 * once, over the same draws: what a greedy batch picks its next point by.
 *
 * @param mean - The predicted means of all candidates, `[m]`.
 * @param cov - Their joint covariance, `[m, m]`.
 * @param chosen - The candidates already in the batch.
 * @param best - The best (smallest) value so far.
 * @param draws - Standard normal draws `[S, chosen + 1]` (common to every candidate).
 * @returns The q-EI of `chosen` with each candidate added, `[m]`.
 * @throws OmaiError with code `value` when the draws do not have one column more than the points chosen.
 * @concept bayesian-optimisation
 * @example
 * ```ts
 * import { batchExpectedImprovement } from 'omai-engine/tune'
 * import { key, normal } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two candidates alike and one independent of them: having chosen the first, its twin adds nothing.
 * const cov = [[1, 1, 0], [1, 1, 0], [0, 0, 1]]
 * const q = toFlat(batchExpectedImprovement([0, 0, 0], cov, [0], 0, normal(key(0), [4000, 2])))
 * (q[2] ?? 0) > (q[1] ?? 0) + 0.2 // => true
 * ```
 */
export function batchExpectedImprovement(
  mean: TensorLike,
  cov: TensorLike,
  chosen: readonly number[],
  best: number,
  draws: TensorLike,
): Value {
  const mu = asTensor(mean) as Tensor
  const k = asTensor(cov) as Tensor
  const z = asTensor(draws) as Tensor
  const j = chosen.length
  const m = mu.shape[0] ?? 0
  if (z.shape.length !== 2 || z.shape[1] !== j + 1)
    throw new OmaiError('value', `batchExpectedImprovement: the draws must be [S, ${j + 1}]`)
  const last = reshape(sliceAxis(z, 1, j, j + 1), [-1, 1])
  const variances = diagonal(k)
  let loading: Value = zeros([0, m])
  let explained: Value = zeros([m])
  // The smallest value among the points chosen, in each draw [S, 1].
  let lowest: Value = full([z.shape[0] ?? 0, 1], best)
  let shared: Value = zeros([z.shape[0] ?? 0, m])
  if (j > 0) {
    const at = asTensor(chosen, 'int32')
    const rows = take(k, at, 0)
    const l = choleskyJitter(take(rows, at, 1)).l
    loading = solveTriangular(l, rows, { lower: true })
    explained = sum(mul(loading, loading), 0)
    const head = sliceAxis(z, 1, 0, j)
    const taken = add(take(mu, at, 0), matmul(head, transpose(l)))
    lowest = minimum(lowest, min(taken, 1, true))
    shared = matmul(head, loading)
  }
  const rest = sqrt(maximum(sub(variances, explained), 0))
  const candidate = add(add(mu, shared), mul(last, rest))
  return meanAlong(maximum(sub(best, minimum(lowest, candidate)), 0), 0)
}

/** E[(u - Y)^+] for Y ~ N(mu, sigma^2), broadcast: (u - mu) Phi((u - mu) / sigma) + sigma phi((u - mu) / sigma). */
function shortfall(u: Value, mu: Value, sigma: Value): Value {
  const d = sub(u, mu)
  const z = div(d, sigma)
  return add(mul(d, ndtr(z)), mul(sigma, normalPdf(z)))
}

/** The non-dominated points of a two-objective front inside the reference box, sorted by the first objective. */
function staircase(front: readonly (readonly number[])[], reference: readonly [number, number]): [number, number][] {
  const inside = front
    .map((p) => [p[0] ?? Number.NaN, p[1] ?? Number.NaN] as [number, number])
    .filter(([a, b]) => a < reference[0] && b < reference[1])
    .sort((p, r) => p[0] - r[0] || p[1] - r[1])
  const kept: [number, number][] = []
  for (const p of inside) if (kept.length === 0 || p[1] < (kept.at(-1) as [number, number])[1]) kept.push(p)
  return kept
}

/**
 * The exact expected hypervolume improvement of candidate points for two minimised objectives with independent
 * Gaussian predictions (Emmerich et al.): the region the front leaves undominated inside the reference box is cut into
 * vertical strips at the front's points, strip j spanning [p_j1, p_(j+1)1) below height p_j2 (the first strip open to
 * the left below the reference, the last closed by it), and the expected improvement is the sum over strips of
 * (psi1(right) - psi1(left)) psi2(height), with psi(u) = E[(u - Y)^+] = (u - mu) Phi((u - mu) / sigma) + sigma
 * phi((u - mu) / sigma). Points of the front outside the box or dominated are ignored; with no front it is the
 * expected area dominated inside the box.
 *
 * @param means - Predicted means, [n, 2].
 * @param stds - Predicted standard deviations, [n, 2] (zero for a known point gives its hypervolume improvement).
 * @param front - The current front, [k, 2] (any points: the non-dominated ones inside the box are used).
 * @param reference - The reference point.
 * @returns The expected improvement of each candidate, [n].
 * @throws OmaiError with code `shape` unless the predictions are [n, 2] and the reference has two values.
 * @concept hypervolume
 * @reference Emmerich, Giannakoglou and Naujoks (2006), Single- and multiobjective evolutionary optimization assisted
 *   by Gaussian random field metamodels; Emmerich, Yang, Deutz, Wang and Fonseca (2016), A multicriteria
 *   generalization of Bayesian global optimization.
 * @example
 * ```ts
 * import { expectedHypervolumeImprovement } from 'omai-engine/tune'
 * import { toFlat } from 'omai-engine/tensor'
 * // A known point at (1, 1) adds the 2 x 2 square below the reference (3, 3) when the front is empty.
 * toFlat(expectedHypervolumeImprovement([[1, 1]], [[0, 0]], [], [3, 3])) // => [4]
 * ```
 */
export function expectedHypervolumeImprovement(
  means: TensorLike,
  stds: TensorLike,
  front: TensorLike,
  reference: TensorLike,
): Value {
  const referenceFlat = toVector(reference, 'expectedHypervolumeImprovement')
  const frontRows = toMatrix(front, 'expectedHypervolumeImprovement')
  const mu = asTensor(means)
  const sd = asTensor(stds)
  if (mu.shape.length !== 2 || mu.shape[1] !== 2 || sd.shape.join() !== mu.shape.join() || referenceFlat.length !== 2)
    throw new OmaiError(
      'shape',
      'expectedHypervolumeImprovement: predictions must be [n, 2] and the reference two values',
    )
  const r: [number, number] = [referenceFlat[0] as number, referenceFlat[1] as number]
  const points = staircase(frontRows, r)
  const column = (x: Value, j: number): Value => sliceAxis(x, 1, j, j + 1)
  const mu1 = column(mu, 0)
  const mu2 = column(mu, 1)
  const sd1 = maximum(column(sd, 0), TINY)
  const sd2 = maximum(column(sd, 1), TINY)
  // Strip j (0..k): left edge p_j1 (none for j = 0), right edge p_(j+1)1 (r1 for the last), height p_j2 (r2 for j = 0).
  const rights = reshape(asTensor([...points.map((p) => p[0]), r[0]]), [1, -1])
  const heights = reshape(asTensor([r[1], ...points.map((p) => p[1])]), [1, -1])
  const n = mu.shape[0] ?? 0
  const left =
    points.length === 0
      ? zeros([n, 1])
      : concat([zeros([n, 1]), shortfall(reshape(asTensor(points.map((p) => p[0])), [1, -1]), mu1, sd1)], 1)
  const width = sub(shortfall(rights, mu1, sd1), left)
  return sum(mul(width, shortfall(heights, mu2, sd2)), 1)
}
