/**
 * The draws every importance check of a fitted guide starts from: S draws of the guide at fixed parameters, the model's and
 * the guide's log density at each, and the log importance ratios log p(x, z) - log q(z) between them. The ratios are what the
 * Pareto k-hat (`psisKhat`) and the importance-weighted evidence (`importanceBound`) read. Where the guide has a discrete
 * site that is summed out (the component of the mixture guide), q is the marginal over it, so the ratios are those of the
 * guide's own distribution of the latents and not of the augmented one.
 */

import { OmaiError } from '../../../base/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import {
  abs,
  arange,
  cast,
  div,
  item,
  logsumexp,
  max,
  maximum,
  mean,
  primalOf,
  reshape,
  stack,
  std,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { traceLogJoint } from '../../density.ts'
import { stackSiteValues } from '../../engines/importance.ts'
import { isFiniteDiscrete, type ProgramTrace, substitute, traceOf } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'
import { type Particle, particle } from '../estimators/elbo.ts'

/** What every check of a fitted guide takes: the guide's parameters (constrained, as the posterior builders read them), the key and the draws. */
export interface GuideDrawOptions<D = void> {
  /** The guide's parameters on the constrained scale, by name (the values of both programs' `param` sites). */
  readonly params: Readonly<Record<string, TensorLike>>
  /** The data both programs are run on (default `undefined`: the program is closed over its data). */
  readonly data?: D
  /** Draw `i` of the guide is made from `foldIn(key, i)`. */
  readonly key: Key
  /** The number of draws of the guide (default 1000, at least 25 for the Pareto fit). */
  readonly draws?: number
}

/** The draws of a guide and the log densities at them: see {@link guideRatios}. */
export interface GuideRatios {
  /** The number of draws S. */
  readonly draws: number
  /** log p(x, z_s) of the model at each draw, `[S]`, with its own discrete latents summed out. */
  readonly logP: Tensor
  /** log q(z_s) of the guide at each draw, `[S]` (the marginal over a discrete guide site that is summed out). */
  readonly logQ: Tensor
  /** The log importance ratios log p - log q, `[S]`: the log weights of importance sampling from the guide. */
  readonly logRatios: Tensor
  /** The guide's draws of its continuous latent sites, `[S, ...shape]` by site name, on the constrained scale. */
  readonly values: Readonly<Record<string, Tensor>>
  /** Whether the guide is a point mass: every latent coordinate takes one value across the draws, so it has no density to weight by. */
  readonly degenerate: boolean
}

const DEFAULT_DRAWS = 1000

/** The relative spread below which a guide's draws are one point (rounding, not spread). */
const POINT_MASS = 1e-9

/**
 * The latent sites of a guide's trace that are draws of the posterior itself: sampled, not observed, not the auxiliary
 * latent of a joint guide and not a discrete site the guide enumerates.
 */
function latentNames(trace: ProgramTrace): string[] {
  const names: string[] = []
  for (const s of trace.sites.values())
    if (s.type === 'sample' && !s.isObserved && s.infer.isAuxiliary !== true && s.infer.enumerate === undefined)
      names.push(s.name)
  return names
}

/** One discrete guide site the guide enumerates: its name, dtype, lowest value and number of states. */
interface Enumerated {
  readonly name: string
  readonly dtype: Value['dtype']
  readonly low: number
  readonly states: number
}

/** The guide's enumerated sites in a trace (the component of a mixture guide): scalar sites on a finite discrete support. */
function enumeratedSites(trace: ProgramTrace): Enumerated[] {
  const out: Enumerated[] = []
  for (const s of trace.sites.values()) {
    if (s.type !== 'sample' || s.isObserved || s.infer.enumerate === undefined) continue
    const support = s.fn.support
    if (!isFiniteDiscrete(support) || s.value.shape.length > 0)
      throw new OmaiError(
        'value',
        `guideRatios: the enumerated guide site ${s.name} must be a scalar on a finite discrete support`,
        { site: s.name },
      )
    const [low, high] =
      support.kind === 'boolean' ? [0, 1] : support.kind === 'integerInterval' ? [support.low, support.high] : [0, 0]
    out.push({ name: s.name, dtype: s.value.dtype, low, states: high - low + 1 })
  }
  return out
}

/** The values of the enumerated sites at joint state `index` (the last site's value varies fastest). */
function cellValues(sites: readonly Enumerated[], index: number): Record<string, Value> {
  const out: Record<string, Value> = {}
  let rest = index
  for (let i = sites.length - 1; i >= 0; i--) {
    const e = sites[i] as Enumerated
    out[e.name] = cast(tensor(e.low + (rest % e.states)), e.dtype)
    rest = Math.floor(rest / e.states)
  }
  return out
}

/**
 * log q at a draw with the guide's enumerated sites summed out: the guide's log density at the draw's other values for each
 * joint state of the enumerated sites, and the log of the sum of their exponentials.
 */
function marginalLogQ<D>(
  guide: Model<D>,
  params: Readonly<Record<string, TensorLike>>,
  data: D,
  drawn: ProgramTrace,
  sites: readonly Enumerated[],
): Value {
  const values: Record<string, Value> = {}
  for (const s of drawn.sites.values())
    if (s.type === 'sample' && !s.isObserved && s.infer.enumerate === undefined) values[s.name] = s.value
  const cells = sites.reduce((a, e) => a * e.states, 1)
  const logQs = toFlat(arange(cells)).map((c) =>
    traceLogJoint(traceOf(substitute(guide, { ...params, ...values, ...cellValues(sites, c) }), data)),
  )
  return logsumexp(stack(logQs), 0)
}

/**
 * Draw a guide S times at fixed parameters and evaluate the model and the guide at each draw: the log importance ratios
 * log p(x, z) - log q(z) and the draws themselves. The model's finite discrete latents are summed out, as in every ELBO
 * estimator, and so is a discrete site of the guide that the guide enumerates, so the ratios are those of the distribution the
 * guide gives the latents. A model whose plates are subsampled gives noisy ratios (the likelihood is a minibatch estimate).
 *
 * @param guide - An automatic guide or a guide written by hand.
 * @param model - The model (the program, closed over its data or given `data`).
 * @param options - The parameters, the key and the number of draws.
 * @returns The draws, the log densities and the ratios.
 * @throws OmaiError with code `value` for fewer than 2 draws.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, guideRatios, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * // The exact posterior of m is N(1, 1/2): a guide at those parameters has ratios that do not vary.
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const params = { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 }
 * const r = guideRatios(autoNormal(model), model, { params, key: key(0), draws: 50 })
 * [r.draws, r.values['m']?.shape] // => [50, [50]]
 * ```
 */
export function guideRatios<D = void>(guide: Model<D>, model: Model<D>, options: GuideDrawOptions<D>): GuideRatios {
  const n = options.draws ?? DEFAULT_DRAWS
  if (!(Number.isInteger(n) && n >= 2))
    throw new OmaiError('value', 'guideRatios: draws must be an integer of at least 2')
  const data = options.data as D
  const draws: Particle[] = toFlat(arange(n)).map((i) =>
    particle(foldIn(options.key, i), model, guide, data, options.params),
  )
  const first = draws[0] as Particle
  const enumerated = enumeratedSites(first.guideTrace)
  const logP = stack(draws.map((p) => p.logP))
  const logQ = stack(
    draws.map((p) =>
      enumerated.length > 0 ? marginalLogQ(guide, options.params, data, p.guideTrace, enumerated) : p.logQ,
    ),
  )
  const values = stackSiteValues(
    draws.map((p) => p.guideTrace),
    latentNames(first.guideTrace),
  )
  // A point mass moves by rounding only: the spread of each coordinate, relative to its size, is at the level of the rounding.
  const spreads = Object.values(values).map((x) => {
    const cols = reshape(x, [n, -1])
    return scalarOf(max(div(std(cols, 0), maximum(abs(mean(cols, 0)), 1))))
  })
  return {
    draws: n,
    logP: primalOf(logP),
    logQ: primalOf(logQ),
    logRatios: primalOf(sub(logP, logQ)),
    values,
    degenerate: spreads.length > 0 && spreads.every((v) => v < POINT_MASS),
  }
}

/** A scalar of a tensor as a number (the diagnostics report numbers). */
export const scalarOf = (x: Value): number => item(primalOf(x))
