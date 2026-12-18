/**
 * How much the posterior depends on the prior and on the likelihood, by power-scaling (Kallioinen, Paananen, Bürkner and
 * Vehtari 2023; ArviZ's `psense`): raise one of them to a power just under and just over one, reach the new posteriors by
 * Pareto-smoothed importance sampling of the draws already made, and measure how far each quantity moved. No refit. A
 * quantity that moves with both is a sign of a prior and data in conflict; one that moves with the prior alone, of a
 * likelihood that says little.
 */

import { OmaiError } from '../../base/index.ts'
import { ess } from '../../sampling/index.ts'
import {
  add,
  argsort,
  asTensor,
  cumsum,
  div,
  dot,
  exp,
  item,
  linspace,
  log2,
  mul,
  neg,
  primalOf,
  reshape,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  type Value,
  where,
} from '../../tensor/index.ts'
import { siteLogProbs } from '../density.ts'
import { substitute, traceOf } from '../handlers.ts'
import type { Model } from '../primitives.ts'
import { importanceWeights, isConstant } from './_weights.ts'

/** What power-scaling reads: draws of the posterior with the log prior and log likelihood of each. */
export interface PowerScaleInput {
  /** The quantities to judge, by name, each `[S]` or `[S, ...shape]`. */
  readonly draws: Readonly<Record<string, TensorLike>>
  /** The log prior density of each draw `[S]`, or its terms `[S, k]`. */
  readonly logPrior: TensorLike
  /** The log likelihood of each draw `[S]`, or pointwise `[S, n]`. */
  readonly logLik: TensorLike
}

/** The options of {@link powerScaleSensitivity}. */
export interface PowerScaleOptions {
  /** The powers below and above one (default 0.99 and 1.01). */
  readonly alphas?: readonly [number, number]
  /** A sensitivity from this up is flagged (default 0.05). */
  readonly threshold?: number
}

/** What the sensitivities of a quantity point to. */
export type PowerScaleDiagnosis = 'potential prior-data conflict' | 'potential strong prior / weak likelihood' | 'ok'

/** The sensitivity of one quantity. */
export interface PowerScaleRow {
  /** The quantity, with its indices (`theta[2]`). */
  readonly name: string
  readonly prior: number
  readonly likelihood: number
  readonly diagnosis: PowerScaleDiagnosis
}

/** The reweighting of one component: what happened inside. */
export interface PowerScaled {
  /** The normalised log weights of the draws at the lower and the upper power, `[2, S]`. */
  readonly logWeights: Tensor
  /** The Pareto k of each reweighting: above 0.7 it is not to be trusted. */
  readonly paretoK: readonly [number, number]
  /** The posterior mean of each quantity at the two powers, `[2, p]`. */
  readonly means: Tensor
  /** The posterior standard deviation of each quantity at the two powers, `[2, p]`. */
  readonly sds: Tensor
}

/** The result of {@link powerScaleSensitivity}. */
export interface PowerScaleResult {
  readonly rows: readonly PowerScaleRow[]
  readonly prior: PowerScaled
  readonly likelihood: PowerScaled
  readonly alphas: readonly [number, number]
  readonly threshold: number
}

/** The component of each draw: its terms summed. */
function perDraw(x: TensorLike, S: number, what: string): Tensor {
  const t = primalOf(asTensor(x)) as Tensor
  if (t.shape[0] !== S || t.shape.length < 1)
    throw new OmaiError('shape', `powerScaleSensitivity: ${what} must have one row per draw (${S})`)
  return (t.shape.length === 1 ? t : primalOf(sum(reshape(t, [S, -1]), 1))) as Tensor
}

/** The weights of raising a component to the power `alpha`: PSIS of (alpha - 1) times its log density. */
function powerWeights(component: Tensor, alpha: number): { readonly logWeights: Tensor; readonly k: number } {
  // A flat component (a flat prior) has no effective sample size and weighs every draw alike.
  const rEff = isConstant(component) ? undefined : ess(component, { method: 'tail', prob: 0.05, relative: true })
  const r = importanceWeights(primalOf(mul(component, alpha - 1)) as Tensor, rEff)
  return { logWeights: r.logWeights, k: r.paretoK }
}

/** p log2 p with 0 log 0 = 0, for an array of probabilities. */
const log2OrZero = (p: Value): Value => log2(where(p, p, 1))

/**
 * The cumulative Jensen-Shannon distance between the draws and the same draws reweighted (ArviZ's `_cjs_dist`): the two
 * empirical distribution functions over the sorted draws, in [0, 1].
 */
function cjsDistance(x: Value, weights: Tensor): number {
  const S = weights.shape[0] ?? 0
  const order = primalOf(argsort(x)) as Tensor<'int32'>
  const sorted = take(x, order, 0)
  const w = take(weights, order, 0)
  const width = sub(sliceAxis(sorted, 0, 1, S), sliceAxis(sorted, 0, 0, S - 1))
  const p = linspace(1 / S, 1 - 1 / S, S - 1)
  const q = sliceAxis(cumsum(div(w, sum(w))), 0, 0, S - 1)
  const pArea = item(dot(p, width))
  const qArea = item(dot(q, width))
  const middle = log2OrZero(mul(0.5, add(p, q)))
  const half = 0.5 / Math.LN2
  const pq = item(dot(width, mul(p, sub(log2OrZero(p), middle)))) + half * (qArea - pArea)
  const qp = item(dot(width, mul(q, sub(log2OrZero(q), middle)))) + half * (pArea - qArea)
  return Math.sqrt((Math.max(0, pq) + Math.max(0, qp)) / (pArea + qArea))
}

/** The derivative of the distance with respect to log2 of the power, averaged over the two sides (ArviZ). */
function sensitivity(x: Value, lower: Tensor, upper: Tensor, alphas: readonly [number, number]): number {
  const distance = (w: Tensor): number => Math.max(cjsDistance(x, w), cjsDistance(neg(x), w))
  return (-distance(lower) / Math.log2(alphas[0]) + distance(upper) / Math.log2(alphas[1])) / 2
}

function diagnose(prior: number, likelihood: number, threshold: number): PowerScaleDiagnosis {
  if (prior >= threshold && likelihood >= threshold) return 'potential prior-data conflict'
  if (prior > threshold && threshold > likelihood) return 'potential strong prior / weak likelihood'
  return 'ok'
}

/**
 * The sensitivity of each posterior quantity to power-scaling the prior and the likelihood (ArviZ's `psense_summary`).
 *
 * @param input - The draws with their log prior and log likelihood (see `powerScaleDensities` for a program).
 * @param options - The powers and the threshold.
 * @returns A row per quantity with both sensitivities and a diagnosis, and the reweightings.
 * @throws OmaiError with code `shape` when the draws disagree in number, or `value` for powers not on both sides of 1
 *   or fewer than 25 draws.
 * @concept sensitivity-analysis
 * @index function Prior and likelihood sensitivity of a posterior by power-scaling.
 * @example
 * ```ts
 * import { powerScaleSensitivity } from 'omai-engine/probprog/validation'
 * import { key, normal } from 'omai-engine/random'
 * import { mul, square, sub } from 'omai-engine/tensor'
 * // m ~ N(0, 1) and one observation y = 4 with sd 1: the posterior N(2, 1 / 2) sits between them, so both move it.
 * const m = normal(key(0), [2000], { loc: 2, scale: Math.SQRT1_2 })
 * const result = powerScaleSensitivity({ draws: { m }, logPrior: mul(square(m), -0.5), logLik: mul(square(sub(4, m)), -0.5) })
 * result.rows[0]?.diagnosis // => 'potential prior-data conflict'
 * ```
 */
export function powerScaleSensitivity(input: PowerScaleInput, options: PowerScaleOptions = {}): PowerScaleResult {
  const alphas = options.alphas ?? [0.99, 1.01]
  const threshold = options.threshold ?? 0.05
  if (!(alphas[0] > 0 && alphas[0] < 1 && alphas[1] > 1))
    throw new OmaiError('value', 'powerScaleSensitivity: the powers must lie on the two sides of 1')
  const entries = Object.entries(input.draws)
  if (entries.length === 0) throw new OmaiError('value', 'powerScaleSensitivity: no draws')
  const S = asTensor(entries[0]?.[1] as TensorLike).shape[0] ?? 0
  const names: string[] = []
  const columns: Value[] = []
  for (const [name, value] of entries) {
    const t = primalOf(asTensor(value)) as Tensor
    if (t.shape[0] !== S) throw new OmaiError('shape', `powerScaleSensitivity: ${name} must have ${S} draws`)
    if (t.shape.length === 1) {
      names.push(name)
      columns.push(t)
      continue
    }
    const matrix = reshape(t, [S, -1])
    const p = matrix.shape[1] ?? 0
    for (let j = 0; j < p; j++) {
      names.push(`${name}[${j}]`)
      columns.push(primalOf(take(matrix, j, 1)))
    }
  }
  const scale = (component: Tensor): PowerScaled & { readonly weights: readonly [Tensor, Tensor] } => {
    const sides = alphas.map((a) => powerWeights(component, a))
    const [lower, upper] = sides.map((s) => primalOf(exp(s.logWeights)) as Tensor) as [Tensor, Tensor]
    const moments = [lower, upper].map((w) => {
      const means = columns.map((x) => sum(mul(w, x)))
      const sds = columns.map((x, j) => sqrt(sum(mul(w, square(sub(x, means[j] as Value))))))
      return { means: stack(means, 0), sds: stack(sds, 0) }
    })
    return {
      weights: [lower, upper],
      logWeights: primalOf(
        stack(
          sides.map((s) => s.logWeights),
          0,
        ),
      ) as Tensor,
      paretoK: [sides[0]?.k ?? 0, sides[1]?.k ?? 0],
      means: primalOf(
        stack(
          moments.map((m) => m.means),
          0,
        ),
      ) as Tensor,
      sds: primalOf(
        stack(
          moments.map((m) => m.sds),
          0,
        ),
      ) as Tensor,
    }
  }
  const priorTerm = perDraw(input.logPrior, S, 'logPrior')
  const likelihoodTerm = perDraw(input.logLik, S, 'logLik')
  const prior = scale(priorTerm)
  const likelihood = scale(likelihoodTerm)
  // The distance between equal weights is a rounding error, not zero: say zero where nothing was scaled.
  const flat = [isConstant(priorTerm), isConstant(likelihoodTerm)]
  const rows = columns.map((x, j): PowerScaleRow => {
    const p = flat[0] ? 0 : sensitivity(x, prior.weights[0], prior.weights[1], alphas)
    const l = flat[1] ? 0 : sensitivity(x, likelihood.weights[0], likelihood.weights[1], alphas)
    return { name: names[j] as string, prior: p, likelihood: l, diagnosis: diagnose(p, l, threshold) }
  })
  const bare = ({ weights: _, ...rest }: typeof prior): PowerScaled => rest
  return { rows, prior: bare(prior), likelihood: bare(likelihood), alphas: [alphas[0], alphas[1]], threshold }
}

/**
 * The log prior and log likelihood of each posterior draw of a program, for {@link powerScaleSensitivity}: the log
 * densities of its latent sites on one side, of its observed sites and factors on the other.
 *
 * @param model - The program.
 * @param draws - Posterior draws by latent site, `[S, ...shape]`.
 * @param data - The data.
 * @returns `logPrior` and `logLik`, each `[S]`.
 * @throws OmaiError with code `value` for no draws.
 * @concept sensitivity-analysis
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { observe, sample } from 'omai-engine/probprog'
 * import { powerScaleDensities } from 'omai-engine/probprog/validation'
 * import { tensor } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 0) }
 * const d = powerScaleDensities(model, { m: tensor([0, 1]) }, undefined)
 * d.logPrior.shape // => [2]
 * ```
 */
export function powerScaleDensities<D = void>(
  model: Model<D>,
  draws: Readonly<Record<string, TensorLike>>,
  data: D,
): { readonly logPrior: Tensor; readonly logLik: Tensor } {
  const entries = Object.entries(draws).map(([name, v]) => [name, primalOf(asTensor(v)) as Tensor] as const)
  const S = entries[0]?.[1].shape[0] ?? 0
  if (S === 0) throw new OmaiError('value', 'powerScaleDensities: no draws')
  const prior: Value[] = []
  const likelihood: Value[] = []
  for (let i = 0; i < S; i++) {
    const values = Object.fromEntries(entries.map(([name, t]) => [name, primalOf(take(t, i, 0))]))
    const trace = traceOf(substitute(model, values), data)
    let lp: Value = asTensor(0)
    let ll: Value = asTensor(0)
    for (const [name, value] of Object.entries(siteLogProbs(trace))) {
      const site = trace.sites.get(name)
      if (site?.type === 'sample' && (site.isObserved || site.isFactor)) ll = add(ll, value)
      else lp = add(lp, value)
    }
    prior.push(lp)
    likelihood.push(ll)
  }
  return { logPrior: primalOf(stack(prior, 0)) as Tensor, logLik: primalOf(stack(likelihood, 0)) as Tensor }
}
