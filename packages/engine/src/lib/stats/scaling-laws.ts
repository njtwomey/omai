/**
 * Neural scaling laws of language-model pretraining: the loss law L(N, D) = E + A / N^alpha + B / D^beta of Hoffmann et
 * al. (2022) fitted to runs (`fitScalingLaw`, nonlinear least squares on the log loss from a grid of starts), what a
 * fitted law says about allocations (the compute-optimal split of a FLOP budget, the tokens a model of a given size needs
 * for a loss, the model size that minimises training plus inference FLOPs at a fixed loss), and the data-constrained law of
 * Muennighoff et al. (2023), where repeated tokens and surplus parameters count for less. Compute is the usual 6 N D for
 * training and 2 N per token for inference.
 */

import { OmaiError } from '../base/index.ts'
import { brentq } from '../numerics/roots/index.ts'
import { curveFit, type RobustLoss } from '../optim/index.ts'
import {
  add,
  arange,
  log,
  logsumexp,
  mul,
  outer,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  take,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'

/** The constants of L(N, D) = E + A / N^alpha + B / D^beta: loss in nats per token, N parameters, D tokens. */
export interface ScalingLaw {
  /** The irreducible loss. */
  readonly E: number
  /** The parameter term's coefficient. */
  readonly A: number
  /** The data term's coefficient. */
  readonly B: number
  /** The parameter exponent. */
  readonly alpha: number
  /** The data exponent. */
  readonly beta: number
}

/** One training run: N parameters, D tokens, the final loss. */
export interface ScalingRun {
  readonly n: number
  readonly d: number
  readonly loss: number
}

/** Options of {@link fitScalingLaw}. */
export interface ScalingFitOptions {
  /** Keep the irreducible loss E (default true); false fixes it at 0, a pure sum of two power laws. */
  readonly irreducible?: boolean
  /** A robust loss on the log-loss residuals (default 'linear', plain least squares; Hoffmann et al. use Huber). */
  readonly loss?: RobustLoss
  /** The residual scale of the robust loss (default 1). */
  readonly fScale?: number
  /**
   * Starting parameters, each `[a, b, alpha, beta, e]` with A = exp(a), B = exp(b), E = exp(e) (`e` left out without the
   * irreducible loss). Default: a grid of eight, with a = b in {5, 10}, alpha = beta in {0.2, 0.5} and e in {0, 0.5}.
   */
  readonly starts?: readonly (readonly number[])[]
}

/** A fitted law with the residual cost and the covariance of its constants. */
export interface ScalingFit extends ScalingLaw {
  /** Half the sum of squared log-loss residuals (the robust cost with a robust loss). */
  readonly cost: number
  /** The covariance of the constants `[k, k]`, in the order of `names` (Infinity when the runs do not determine it). */
  readonly pcov: Tensor
  /** The constants of the rows and columns of `pcov`: E, A, B, alpha, beta (without E when it is fixed at 0). */
  readonly names: readonly string[]
}

const checkLaw = (law: ScalingLaw, who: string): void => {
  if (!(law.A > 0 && law.B > 0 && law.alpha > 0 && law.beta > 0 && law.E >= 0))
    throw new OmaiError('value', `${who}: the law needs positive A, B, alpha and beta and a non-negative E`)
}

/**
 * The loss a law predicts for N parameters trained on D tokens.
 *
 * @param law - The constants.
 * @param n - Parameters.
 * @param d - Training tokens.
 * @returns `E + A / N^alpha + B / D^beta`.
 * @index function Loss a scaling law predicts for a model and data size.
 * @example
 * ```ts
 * import { scalingLawLoss } from 'omai-engine/stats'
 * scalingLawLoss({ E: 1.5, A: 400, B: 400, alpha: 0.5, beta: 0.5 }, 1e4, 1e4) // => 9.5
 * ```
 */
export function scalingLawLoss(law: ScalingLaw, n: number, d: number): number {
  return law.E + law.A / n ** law.alpha + law.B / d ** law.beta
}

/**
 * Fit the loss law L(N, D) = E + A / N^alpha + B / D^beta to runs (Hoffmann et al. 2022, approach 3): least squares of
 * log L against `log(exp(a - alpha ln N) + exp(b - beta ln D) + exp(e))`, from a grid of starting points, keeping the fit
 * with the lowest cost. A robust loss on the log residuals is an option, as is dropping the irreducible term.
 *
 * @param runs - Runs `{ n, d, loss }`, at least as many as the law has constants (five, four without E).
 * @param options - `irreducible`, `loss`, `fScale` and `starts`.
 * @returns The constants, the cost of the fit and the covariance of the constants (the delta method from the covariance of
 *   `a, b, alpha, beta, e`, scaled by the residual variance).
 * @throws OmaiError (`value`) for too few runs or a run with a non-positive or non-finite entry, (`convergence`) when no
 *   start converges.
 * @reference Hoffmann et al. (2022), Training compute-optimal large language models.
 * @concept scaling-laws
 * @index function Fit the Chinchilla loss law E + A/N^a + B/D^b to training runs.
 * @example
 * ```ts
 * import { fitScalingLaw, scalingLawLoss } from 'omai-engine/stats'
 * const law = { E: 1.8, A: 480, B: 2000, alpha: 0.35, beta: 0.37 }
 * const runs = [1e7, 1e8, 1e9].flatMap((n) => [20, 80].map((r) => ({ n, d: r * n, loss: scalingLawLoss(law, n, r * n) })))
 * const fit = fitScalingLaw(runs, { starts: [[6, 7, 0.3, 0.3, 0.5]] })
 * [fit.E, fit.alpha, fit.beta].map((v) => v.toFixed(2)) // => ['1.80', '0.35', '0.37']
 * ```
 */
export function fitScalingLaw(runs: readonly ScalingRun[], options: ScalingFitOptions = {}): ScalingFit {
  const irreducible = options.irreducible ?? true
  const count = irreducible ? 5 : 4
  if (runs.length < count)
    throw new OmaiError('value', `fitScalingLaw: ${count} constants need at least ${count} runs, got ${runs.length}`)
  for (const r of runs)
    if (!(r.n > 0 && r.d > 0 && r.loss > 0) || ![r.n, r.d, r.loss].every(Number.isFinite))
      throw new OmaiError('value', 'fitScalingLaw: every run needs a positive, finite n, d and loss')
  const lnN = log(tensor(runs.map((r) => r.n)))
  const lnD = log(tensor(runs.map((r) => r.d)))
  const target = log(tensor(runs.map((r) => r.loss)))
  const model = (_runs: Value, p: unknown): Value => {
    const at = (i: number): Value => sliceAxis(p as Value, 0, i, i + 1)
    const fromN = sub(at(0), mul(at(2), lnN))
    const fromD = sub(at(1), mul(at(3), lnD))
    const terms = irreducible ? [fromN, fromD, add(zeros([runs.length]), at(4))] : [fromN, fromD]
    return logsumexp(stack(terms, 1), 1)
  }
  const starts: (readonly number[])[] = [...(options.starts ?? [])]
  if (options.starts === undefined)
    for (const a of [5, 10])
      for (const exponent of [0.2, 0.5])
        for (const e of irreducible ? [0, 0.5] : [0])
          starts.push(irreducible ? [a, a, exponent, exponent, e] : [a, a, exponent, exponent])
  let best: { readonly p: readonly number[]; readonly cost: number; readonly pcov: Tensor } | undefined
  for (const start of starts) {
    if (start.length !== count)
      throw new OmaiError('value', `fitScalingLaw: a start needs ${count} numbers, got ${start.length}`)
    try {
      const fit = curveFit(model, arange(runs.length), target, [...start], {
        ...(options.loss === undefined ? {} : { loss: options.loss }),
        ...(options.fScale === undefined ? {} : { fScale: options.fScale }),
      })
      const cost = fit.result.cost
      if (Number.isFinite(cost) && (best === undefined || cost < best.cost))
        best = { p: toFlat(fit.popt as Value), cost, pcov: fit.pcov }
    } catch (error) {
      // A start that does not converge is skipped; another start serves.
      if (!(error instanceof OmaiError && error.code === 'convergence')) throw error
    }
  }
  if (best === undefined) throw new OmaiError('convergence', 'fitScalingLaw: no start converged')
  const [a, b, alpha, beta] = best.p as [number, number, number, number]
  const e = irreducible ? Math.exp(best.p[4] as number) : 0
  const law: ScalingLaw = { E: e, A: Math.exp(a), B: Math.exp(b), alpha, beta }
  // Constants in the order E, A, B, alpha, beta from the parameters a, b, alpha, beta, e: a diagonal scaling of a permutation.
  const order = irreducible ? [4, 0, 1, 2, 3] : [0, 1, 2, 3]
  const scale = tensor(irreducible ? [law.E, law.A, law.B, 1, 1] : [law.A, law.B, 1, 1])
  const permuted = take(take(best.pcov, tensor(order, { dtype: 'int32' }), 0), tensor(order, { dtype: 'int32' }), 1)
  return {
    ...law,
    cost: best.cost,
    pcov: mul(permuted, outer(scale, scale)) as Tensor,
    names: irreducible ? ['E', 'A', 'B', 'alpha', 'beta'] : ['A', 'B', 'alpha', 'beta'],
  }
}

/**
 * The compute-optimal split of a training budget: the N and D with 6 N D = C that minimise the law's loss, in closed form
 * `N = G (C / 6)^(beta / (alpha + beta))` with `G = (alpha A / (beta B))^(1 / (alpha + beta))`.
 *
 * @param law - The constants.
 * @param flops - The training budget C in FLOPs.
 * @returns The parameters, the tokens and the loss there.
 * @throws OmaiError (`value`) for a law with a non-positive constant or a non-positive budget.
 * @concept scaling-laws
 * @index function Compute-optimal parameters and tokens for a FLOP budget under a loss law.
 * @example
 * ```ts
 * import { computeOptimal } from 'omai-engine/stats'
 * const law = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 }
 * const best = computeOptimal(law, 5.76e23)
 * [(best.n / 1e9).toFixed(1), (best.d / 1e12).toFixed(2), best.loss.toFixed(3)] // => ['72.2', '1.33', '1.974']
 * ```
 */
export function computeOptimal(law: ScalingLaw, flops: number): { n: number; d: number; loss: number } {
  checkLaw(law, 'computeOptimal')
  if (!(flops > 0)) throw new OmaiError('value', `computeOptimal: the budget must be positive, got ${flops}`)
  const g = ((law.alpha * law.A) / (law.beta * law.B)) ** (1 / (law.alpha + law.beta))
  const n = g * (flops / 6) ** (law.beta / (law.alpha + law.beta))
  const d = flops / (6 * n)
  return { n, d, loss: scalingLawLoss(law, n, d) }
}

/**
 * The tokens a model of N parameters needs to reach a loss: the D with `E + A / N^alpha + B / D^beta = loss`.
 *
 * @param law - The constants.
 * @param n - Parameters.
 * @param loss - The target loss.
 * @returns D, or Infinity when the loss is out of reach at that size (at or below `E + A / N^alpha`).
 * @concept scaling-laws
 * @index function Training tokens a model needs to reach a loss.
 * @example
 * ```ts
 * import { scalingLawLoss, tokensForLoss } from 'omai-engine/stats'
 * const law = { E: 1.5, A: 400, B: 400, alpha: 0.5, beta: 0.5 }
 * Math.round(tokensForLoss(law, 1e4, scalingLawLoss(law, 1e4, 2e5))) // => 200000
 * tokensForLoss(law, 1e4, 5) // => Infinity
 * ```
 */
export function tokensForLoss(law: ScalingLaw, n: number, loss: number): number {
  checkLaw(law, 'tokensForLoss')
  const rest = loss - law.E - law.A / n ** law.alpha
  return rest > 0 ? (law.B / rest) ** (1 / law.beta) : Number.POSITIVE_INFINITY
}

/**
 * The inference-aware allocation (Sardana et al. 2024): the model size that reaches a loss with the fewest lifetime FLOPs,
 * `6 N D + 2 N T` for D training tokens (from {@link tokensForLoss}) and T tokens served. With T = 0 it is the
 * compute-optimal model for that loss; more inference traffic favours a smaller model trained on more tokens. The
 * derivative of the cost in ln N has one root, found by Brent's method on a bracket that grows until it holds it.
 *
 * @param law - The constants.
 * @param loss - The target loss, above E.
 * @param inferenceTokens - T, the tokens the model will serve (not negative).
 * @returns The size, the training tokens, the training and inference FLOPs and their sum.
 * @throws OmaiError (`value`) for a loss at or below E or a negative T.
 * @reference Sardana, Portes, Doubov and Frankle (2024), Beyond Chinchilla-optimal: accounting for inference in language
 *   model scaling laws.
 * @concept scaling-laws
 * @index function The model size and tokens minimising training plus inference FLOPs at a loss.
 * @example
 * ```ts
 * import { inferenceOptimal } from 'omai-engine/stats'
 * const law = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 }
 * const r = inferenceOptimal(law, 2, 1e13)
 * [(r.n / 1e9).toFixed(1), (r.d / 1e12).toFixed(2)] // => ['20.0', '3.01']
 * ```
 */
export function inferenceOptimal(
  law: ScalingLaw,
  loss: number,
  inferenceTokens: number,
): { n: number; d: number; training: number; inference: number; total: number } {
  checkLaw(law, 'inferenceOptimal')
  if (!(loss > law.E)) throw new OmaiError('value', `inferenceOptimal: the loss ${loss} is not above E = ${law.E}`)
  if (!(inferenceTokens >= 0)) throw new OmaiError('value', 'inferenceOptimal: the inference tokens cannot be negative')
  // d cost / d ln N, with R = loss - E - A N^-alpha the part of the loss the data term has left.
  const slope = (u: number): number => {
    const n = Math.exp(u)
    const head = law.A * n ** -law.alpha
    const rest = loss - law.E - head
    const d = (law.B / rest) ** (1 / law.beta)
    return 6 * n * d * (1 - (law.alpha * head) / (law.beta * rest)) + 2 * n * inferenceTokens
  }
  // Below ln N_min the loss cannot be reached; just above it D is huge and the slope negative; far above, positive.
  const uMin = Math.log((law.A / (loss - law.E)) ** (1 / law.alpha))
  const lo = uMin + 1e-9
  let width = 1
  while (!(slope(uMin + width) > 0)) {
    width *= 2
    if (width > 600) throw new OmaiError('convergence', 'inferenceOptimal: no minimum found')
  }
  const n = Math.exp(brentq(slope, lo, uMin + width).root)
  const d = tokensForLoss(law, n, loss)
  return { n, d, training: 6 * n * d, inference: 2 * n * inferenceTokens, total: 6 * n * d + 2 * n * inferenceTokens }
}

/** The repetition half-life of Muennighoff et al. (2023) for repeated tokens (epochs after the first). */
const R_STAR_DATA = 15.39

/** The same for parameters beyond what the unique tokens can use. */
const R_STAR_PARAMS = 5.31

const discounted = (unique: number, total: number, rStar: number): number =>
  total <= unique ? total : unique + unique * rStar * (1 - Math.exp(-(total / unique - 1) / rStar))

/**
 * The effective number of tokens when D tokens are drawn from U unique ones (Muennighoff et al. 2023):
 * `U + U R* (1 - exp(-(D / U - 1) / R*))`. A first pass counts fully, later epochs count for less and less, and the
 * total tends to `U (1 + R*)`.
 *
 * @param unique - U, the unique tokens.
 * @param tokens - D, the tokens trained on (with repeats).
 * @param rStar - R*, the half-life of repetition in epochs (default 15.39, the paper's fit).
 * @returns The effective tokens; D itself when D is at most U.
 * @throws OmaiError (`value`) for non-positive U or R*.
 * @reference Muennighoff et al. (2023), Scaling data-constrained language models.
 * @concept scaling-laws
 * @index function Effective number of tokens when data repeats.
 * @example
 * ```ts
 * import { effectiveTokens } from 'omai-engine/stats'
 * effectiveTokens(100, 80) // => 80
 * effectiveTokens(100, 400, 5).toFixed(2) // => '325.59'
 * ```
 */
export function effectiveTokens(unique: number, tokens: number, rStar: number = R_STAR_DATA): number {
  if (!(unique > 0 && rStar > 0)) throw new OmaiError('value', 'effectiveTokens: unique tokens and R* must be positive')
  return discounted(unique, tokens, rStar)
}

/**
 * The loss of a model of N parameters trained on D tokens drawn from U unique ones (Muennighoff et al. 2023): the loss
 * law at the effective tokens, with the parameters beyond `N_opt(U)`, the size compute-optimal for U tokens, discounted
 * the same way (half-life `rStarParams` in multiples of `N_opt`). `N_opt(U) = G^((alpha + beta) / alpha) U^(beta / alpha)`
 * is the frontier of {@link computeOptimal} solved for the tokens.
 *
 * @param law - The constants of the loss law.
 * @param n - Parameters.
 * @param d - Training tokens, repeats included.
 * @param unique - Unique tokens.
 * @param options - `rStarData` (default 15.39) and `rStarParams` (default 5.31).
 * @returns The predicted loss; the plain law while D is at most U and N at most `N_opt(U)`.
 * @throws OmaiError (`value`) for a law with a non-positive constant, or non-positive sizes or half-lives.
 * @concept scaling-laws
 * @index function Loss under repeated data: Muennighoff's effective tokens and parameters.
 * @example
 * ```ts
 * import { dataConstrainedLoss, scalingLawLoss } from 'omai-engine/stats'
 * const law = { E: 1.87, A: 521, B: 1488, alpha: 0.353, beta: 0.353 }
 * dataConstrainedLoss(law, 1e8, 1e10, 1e10) === scalingLawLoss(law, 1e8, 1e10) // => true
 * dataConstrainedLoss(law, 1e8, 4e10, 1e10) > scalingLawLoss(law, 1e8, 4e10) // => true
 * ```
 */
export function dataConstrainedLoss(
  law: ScalingLaw,
  n: number,
  d: number,
  unique: number,
  options: { readonly rStarData?: number; readonly rStarParams?: number } = {},
): number {
  checkLaw(law, 'dataConstrainedLoss')
  const rData = options.rStarData ?? R_STAR_DATA
  const rParams = options.rStarParams ?? R_STAR_PARAMS
  if (!(n > 0 && d > 0 && unique > 0 && rData > 0 && rParams > 0))
    throw new OmaiError('value', 'dataConstrainedLoss: sizes and half-lives must be positive')
  const g = ((law.alpha * law.A) / (law.beta * law.B)) ** (1 / (law.alpha + law.beta))
  const optimal = g ** ((law.alpha + law.beta) / law.alpha) * unique ** (law.beta / law.alpha)
  const usable = Math.min(n, optimal)
  const effectiveN = n <= usable ? n : usable + usable * rParams * (1 - Math.exp(-(n / usable - 1) / rParams))
  return scalingLawLoss(law, effectiveN, discounted(unique, d, rData))
}
