/**
 * The accuracy of choosing one answer from several sampled ones, in closed form or by quadrature: the plurality vote of
 * k samples against m equally likely wrong answers, resampling against an imperfect verifier, and the best of n
 * samples under a reward model whose scores are normal for correct answers and wider for wrong ones. Also the Monte
 * Carlo value of a prefix from rollouts. These are the curves of test-time compute for language models, free of any
 * model: the inputs are the chance that one sample is right and what the selector can tell.
 */
import { OmaiError } from '../base/index.ts'
import { binomial } from '../dists/index.ts'
import { convolve } from '../numerics/convolution/index.ts'
import { trapezoid } from '../numerics/quadrature/index.ts'
import { lgamma, ndtr, normalPdf } from '../numerics/special/index.ts'
import type { Key } from '../random/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  div,
  exp,
  expandDims,
  greater,
  item,
  linspace,
  mul,
  pow,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'

const unit = (what: string, x: number): void => {
  if (!(x >= 0 && x <= 1)) throw new OmaiError('value', `${what} must be in [0, 1], got ${x}`)
}

/**
 * The probability that the correct answer wins a plurality vote of k independent samples, ties broken uniformly at
 * random. Each sample is correct with probability p; otherwise it is one of m wrong answers, each with probability
 * (1 - p) / m.
 *
 * Given c correct samples, the w = k - c wrong ones fall uniformly into the m cells, and the correct answer wins when no
 * cell holds more than c (sharing the win with the t cells that hold exactly c). The chance of that is a coefficient of
 * a power of a truncated Poisson series: m independent Poisson(w / m) counts conditioned on their sum w are that
 * multinomial, so it is a convolution of Poisson probabilities divided by the Poisson(w) probability of w. Every term
 * lies between 0 and 1 (no factorials), so k can run into the hundreds. Counts of correct samples with binomial weight
 * below 1e-18 are dropped.
 *
 * @param k - Samples in the vote (a positive integer).
 * @param p - The chance that one sample is correct, in [0, 1].
 * @param m - The number of distinct wrong answers (a positive integer).
 * @returns The probability that the correct answer is the one returned.
 * @throws OmaiError with code `value` for a `k` or `m` that is not a positive integer or a `p` outside [0, 1].
 * @concept majority-voting
 * @index function Accuracy of a plurality vote of k samples against m wrong answers.
 * @reference Wang et al. (2023), Self-consistency improves chain of thought reasoning in language models.
 * @example
 * ```ts
 * import { majorityVoteAccuracy } from 'omai-engine/stats'
 * // One wrong answer: three samples, the vote is right when at least two are.
 * majorityVoteAccuracy(3, 0.6, 1) // => 0.648
 * // With every answer equally likely (p = 1 / (m + 1)) the vote is a coin flip among them.
 * majorityVoteAccuracy(50, 0.25, 3) // => 0.25
 * ```
 */
export function majorityVoteAccuracy(k: number, p: number, m: number): number {
  if (!Number.isInteger(k) || k < 1)
    throw new OmaiError('value', `majorityVoteAccuracy: k must be a positive integer, got ${k}`)
  if (!Number.isInteger(m) || m < 1)
    throw new OmaiError('value', `majorityVoteAccuracy: m must be a positive integer, got ${m}`)
  unit('majorityVoteAccuracy: p', p)
  if (p >= 1) return 1
  const weights = toFlat(binomial(k, p).prob(arange(k + 1)))
  let acc = 0
  for (let c = 1; c <= k; c++) {
    const wc = weights[c] as number
    if (wc < 1e-18) continue
    const w = k - c
    if (w === 0) {
      acc += wc
      continue
    }
    const lambda = w / m
    const top = Math.min(c, w)
    // Poisson(lambda) probabilities of 0 .. top.
    const j = arange(top + 1)
    const pois = toFlat(exp(sub(sub(mul(j, Math.log(lambda)), lgamma(add(j, 1))), lambda)))
    // powers[n][i]: probability that n cells, each below c, hold i wrong samples between them.
    const below = asTensor(pois.slice(0, Math.min(c, w + 1)))
    let series: Value = asTensor([1])
    const powers = [toFlat(series)]
    for (let n = 1; n <= m; n++) {
      series = sliceAxis(convolve(series, below), 0, 0, w + 1)
      powers.push(toFlat(series))
    }
    // The Poisson(w) probability of w: exp(-w) w^w / w!.
    const logTotal = -w + w * Math.log(w) - item(lgamma(w + 1))
    let inner = 0
    let choose = 1
    for (let t = 0; t <= m; t++) {
      if (t > 0) choose = (choose * (m - t + 1)) / t
      if (t * c > w) break
      const tie = t === 0 ? 1 : (pois[c] as number) ** t
      inner += (choose * tie * ((powers[m - t] as number[])[w - t * c] ?? 0)) / (1 + t)
    }
    acc += wc * inner * Math.exp(-logTotal)
  }
  return acc
}

/**
 * The limit of {@link majorityVoteAccuracy} as k grows: 1 when the correct answer is more likely than each wrong one
 * (p above (1 - p) / m), 0 when it is less likely, and the tie share 1 / (m + 1) when they are equally likely.
 *
 * @param p - The chance that one sample is correct, in [0, 1].
 * @param m - The number of distinct wrong answers (a positive integer).
 * @returns The limit of the vote's accuracy.
 * @throws OmaiError with code `value` for an `m` that is not a positive integer or a `p` outside [0, 1].
 * @concept majority-voting
 * @index function Large-k limit of majority-vote accuracy.
 * @example
 * ```ts
 * import { majorityVoteLimit } from 'omai-engine/stats'
 * majorityVoteLimit(0.3, 4) // => 1
 * majorityVoteLimit(0.1, 4) // => 0
 * majorityVoteLimit(0.2, 4) // => 0.2
 * ```
 */
export function majorityVoteLimit(p: number, m: number): number {
  if (!Number.isInteger(m) || m < 1)
    throw new OmaiError('value', `majorityVoteLimit: m must be a positive integer, got ${m}`)
  unit('majorityVoteLimit: p', p)
  const wrong = (1 - p) / m
  if (Math.abs(p - wrong) <= 1e-12) return 1 / (m + 1)
  return p > wrong ? 1 : 0
}

/**
 * The accuracy of resampling against a binary verifier: draw n samples, keep those the verifier accepts and return one
 * of them at random; when none is accepted, return one of the n at random. The verifier accepts a correct sample with
 * probability `tpr` and a wrong one with probability `fpr`, independently of everything else.
 *
 * @param n - Samples drawn (a positive integer).
 * @param p - The chance that one sample is correct.
 * @param tpr - The chance that the verifier accepts a correct sample.
 * @param fpr - The chance that the verifier accepts a wrong sample.
 * @returns The probability that the returned sample is correct.
 * @throws OmaiError with code `value` for an `n` below 1 or a probability outside [0, 1].
 * @concept best-of-n
 * @index function Accuracy of returning a random accepted sample among n, given a verifier.
 * @example
 * ```ts
 * import { verifierSelectionAccuracy } from 'omai-engine/stats'
 * // One sample is returned as it comes: the accuracy is p.
 * verifierSelectionAccuracy(1, 0.3, 0.9, 0.2) // => 0.3
 * // A perfect verifier finds a correct sample as soon as there is one.
 * verifierSelectionAccuracy(4, 0.5, 1, 0) // => 0.9375
 * ```
 */
export function verifierSelectionAccuracy(n: number, p: number, tpr: number, fpr: number): number {
  if (!(n >= 1)) throw new OmaiError('value', `verifierSelectionAccuracy: n must be at least 1, got ${n}`)
  unit('verifierSelectionAccuracy: p', p)
  unit('verifierSelectionAccuracy: tpr', tpr)
  unit('verifierSelectionAccuracy: fpr', fpr)
  const right = p * tpr
  const wrong = (1 - p) * fpr
  const none = (1 - right - wrong) ** n
  const accepted = right + wrong > 0 ? right / (right + wrong) : 0
  const fallback = 1 - right - wrong > 0 ? (p * (1 - tpr)) / (1 - right - wrong) : 0
  return (1 - none) * accepted + none * fallback
}

/**
 * The limit of {@link verifierSelectionAccuracy} as n grows: the verifier's precision, p tpr / (p tpr + (1 - p) fpr),
 * however many samples are drawn.
 *
 * @param p - The chance that one sample is correct.
 * @param tpr - The chance that the verifier accepts a correct sample.
 * @param fpr - The chance that the verifier accepts a wrong sample.
 * @returns The precision of the verifier (0 when it accepts nothing).
 * @throws OmaiError with code `value` for a probability outside [0, 1].
 * @concept best-of-n
 * @index function Large-n limit of verifier-selection accuracy.
 * @example
 * ```ts
 * import { verifierCeiling } from 'omai-engine/stats'
 * verifierCeiling(0.2, 0.9, 0.1) // => 0.6923076923076923
 * ```
 */
export function verifierCeiling(p: number, tpr: number, fpr: number): number {
  unit('verifierCeiling: p', p)
  unit('verifierCeiling: tpr', tpr)
  unit('verifierCeiling: fpr', fpr)
  const right = p * tpr
  const wrong = (1 - p) * fpr
  return right + wrong > 0 ? right / (right + wrong) : 0
}

/**
 * A reward model's scores on sampled answers: a correct answer scores N(separation, 1) and a wrong one
 * N(0, wrongSpread^2). A spread above 1 gives wrong answers a heavier upper tail than correct ones, so the best of
 * many samples tends to be wrong.
 */
export interface ScoreModel {
  /** The chance that one sample is correct. */
  readonly p: number
  /** The mean score of a correct answer, in units of its standard deviation. */
  readonly separation: number
  /** The standard deviation of a wrong answer's score (default 1). */
  readonly wrongSpread?: number
}

/** What best-of-n returns for each n. */
export interface BestOfNCurve {
  /** The sample counts asked for. */
  readonly n: Value
  /** The probability that the highest-scored of n samples is correct. */
  readonly accuracy: Value
  /** The mean score of the highest-scored sample (the proxy reward of the pick). */
  readonly score: Value
}

/**
 * Best-of-n under a score model: the chance that the top-scored of n samples is correct, and its mean score. A sample
 * is the pick when its score x beats the other n - 1, so P(pick correct) = n integral p phi(x - d) F(x)^(n - 1) dx,
 * with F the distribution function of the mixture of correct and wrong scores, and the pick's mean score is
 * n integral x f(x) F(x)^(n - 1) dx. Both integrals use the trapezoidal rule on a grid that reaches seven standard
 * deviations beyond both components.
 *
 * @param model - The chance of a correct sample and the two score distributions.
 * @param ns - The sample counts (positive integers; a tensor or an array).
 * @param options - `points`: grid points of the quadrature (default 2401).
 * @returns The accuracy and the mean score of the pick, per sample count.
 * @throws OmaiError with code `value` for a `p` outside [0, 1], a non-positive spread or a sample count below 1.
 * @concept best-of-n
 * @index function Accuracy and mean score of the best of n samples under a reward model.
 * @example
 * ```ts
 * import { bestOfNCurve } from 'omai-engine/stats'
 * import { toFlat } from 'omai-engine/tensor'
 * // One sample is picked as it comes: the accuracy is p.
 * const curve = bestOfNCurve({ p: 0.4, separation: 2 }, [1, 8])
 * toFlat(curve.accuracy)[0] // => 0.4
 * ```
 */
export function bestOfNCurve(
  model: ScoreModel,
  ns: TensorLike,
  options: { readonly points?: number } = {},
): BestOfNCurve {
  const { p, separation: d } = model
  const s = model.wrongSpread ?? 1
  unit('bestOfNCurve: p', p)
  if (!(s > 0)) throw new OmaiError('value', `bestOfNCurve: wrongSpread must be positive, got ${s}`)
  const n = reshape(asTensor(ns), [-1])
  if (toFlat(n).some((v) => !(v >= 1))) throw new OmaiError('value', 'bestOfNCurve: every n must be at least 1')
  const reach = 7 * Math.max(1, s)
  const xs = linspace(-reach, Math.max(d, 0) + reach, options.points ?? 2401)
  const shifted = sub(xs, d)
  const scaled = div(xs, s)
  const correct = mul(normalPdf(shifted), p)
  const wrong = div(mul(normalPdf(scaled), 1 - p), s)
  const cdf = add(mul(ndtr(shifted), p), mul(ndtr(scaled), 1 - p))
  // One row per sample count: F(x)^(n - 1).
  const power = pow(expandDims(cdf, 0), expandDims(sub(n, 1), -1))
  const accuracy = mul(n, trapezoid(mul(expandDims(correct, 0), power), { x: xs, axis: 1 }))
  const score = mul(n, trapezoid(mul(expandDims(mul(xs, add(correct, wrong)), 0), power), { x: xs, axis: 1 }))
  return { n, accuracy, score }
}

/** Monte Carlo values of prefixes from rollouts. */
export interface RolloutValues {
  /** The rollouts from each prefix that reached the right answer. */
  readonly successes: Value
  /** The share of rollouts that reached the right answer: the estimate of the prefix's value. */
  readonly estimate: Value
  /** The standard error of each estimate, from the estimate itself. */
  readonly standardError: Value
  /** The hard label: 1 when any rollout reached the right answer. */
  readonly hard: Value
}

/**
 * Monte Carlo step values as in Math-Shepherd: from each prefix, complete the solution `rollouts` times and count the
 * completions that reach the right answer. The estimate is the share (a binomial draw over the true value), with its
 * standard error and the hard label (any success).
 *
 * @param value - The true chance of finishing correct from each prefix.
 * @param rollouts - Completions per prefix (a positive integer).
 * @param key - Random key.
 * @returns The successes, the estimate, its standard error and the hard label for each prefix.
 * @throws OmaiError with code `value` for `rollouts` that is not a positive integer.
 * @concept process-reward-models
 * @index function Monte Carlo value of prefixes from rollouts: estimate, standard error, any-success label.
 * @example
 * ```ts
 * import { rolloutValues } from 'omai-engine/stats'
 * import { key } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * const r = rolloutValues([0, 1], 8, key(0))
 * toFlat(r.estimate) // => [0, 1]
 * ```
 */
export function rolloutValues(value: TensorLike, rollouts: number, key: Key): RolloutValues {
  if (!Number.isInteger(rollouts) || rollouts < 1)
    throw new OmaiError('value', `rolloutValues: rollouts must be a positive integer, got ${rollouts}`)
  const successes = binomial(rollouts, value).sample(key)
  const estimate = div(successes, rollouts)
  const standardError = sqrt(div(mul(estimate, sub(1, estimate)), rollouts))
  return { successes, estimate, standardError, hard: cast(greater(successes, 0), 'float64') }
}
