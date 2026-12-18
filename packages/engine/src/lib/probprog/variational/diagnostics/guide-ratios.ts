/**
 * The draws every importance check of a fitted guide starts from: S draws of the guide at fixed parameters, the model's and
 * the guide's log density at each, and the log importance ratios log p(x, z) - log q(z) between them. The ratios are what the
 * Pareto k-hat (`psisKhat`) and the importance-weighted evidence (`importanceBound`) read. q is the guide's own log density
 * at the draw: a guide with an auxiliary discrete site that it enumerates (the component of the mixture guide) scores the
 * marginal density of its latents, so the ratios are those of the distribution the guide gives the latents and not of the
 * augmented one.
 */

import { OmaiError } from '../../../base/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import {
  abs,
  arange,
  div,
  item,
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
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { dependsOnEnumeration, hasEnumerated, maxPlateNesting } from '../../_contract.ts'
import { siteLogProbs } from '../../density.ts'
import { stackSiteValues } from '../../engines/importance.ts'
import type { ProgramTrace } from '../../handlers.ts'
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

/** What one site gives the ELBO, averaged over the draws of the guide. */
export interface ElboSiteTerm {
  /** The site's name; `(summed out)` holds the model's enumerated sites and what depends on them, which do not separate. */
  readonly site: string
  /** Whether the site is data. */
  readonly observed: boolean
  /** E_q[log p(site | parents)] under the model, scaled and masked; 0 for a site of the guide alone. */
  readonly logP: number
  /** E_q[log q(site)] under the guide; 0 for a site the guide does not have (the data). */
  readonly logQ: number
  /** `logP - logQ`: the likelihood of a data site, minus the KL cost of a latent one. The terms add up to the ELBO. */
  readonly term: number
}

/** The draws of a guide and the log densities at them: see {@link guideRatios}. */
export interface GuideRatios {
  /** The number of draws S. */
  readonly draws: number
  /** log p(x, z_s) of the model at each draw, `[S]`, with its own discrete latents summed out. */
  readonly logP: Tensor
  /** log q(z_s) of the guide at each draw, `[S]` (a guide with an auxiliary enumerated site scores the marginal over it). */
  readonly logQ: Tensor
  /** The log importance ratios log p - log q, `[S]`: the log weights of importance sampling from the guide. */
  readonly logRatios: Tensor
  /** The guide's draws of its continuous latent sites, `[S, ...shape]` by site name, on the constrained scale. */
  readonly values: Readonly<Record<string, Tensor>>
  /** Whether the guide is a point mass: every latent coordinate takes one value across the draws, so it has no density to weight by. */
  readonly degenerate: boolean
  /** The ELBO of these draws site by site; only when asked for (`bySite`). */
  readonly sites?: readonly ElboSiteTerm[]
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

const SUMMED_OUT = '(summed out)'

/** A trace's log density by site; an enumerated trace keeps what does not separate together, as `total` less the rest. */
function densityBySite(trace: ProgramTrace, total: Value): [string, number][] {
  const enumerated = hasEnumerated(trace)
  const depth = enumerated ? maxPlateNesting(trace) : 0
  const logProbs = siteLogProbs(trace)
  const out: [string, number][] = []
  let rest = scalarOf(total)
  for (const site of trace.sites.values()) {
    if (site.type !== 'sample') continue
    if (enumerated && (site.enumDim !== undefined || dependsOnEnumeration(site, depth))) continue
    const logProb = scalarOf(logProbs[site.name] as Value)
    out.push([site.name, logProb])
    rest -= logProb
  }
  if (enumerated) out.push([SUMMED_OUT, rest])
  return out
}

/** The mean of log p and of log q over the draws, site by site, the model's sites first. */
function siteTerms(draws: readonly Particle[]): ElboSiteTerm[] {
  const sums = new Map<string, { logP: number; logQ: number }>()
  const at = (site: string): { logP: number; logQ: number } => {
    let s = sums.get(site)
    if (s === undefined) {
      s = { logP: 0, logQ: 0 }
      sums.set(site, s)
    }
    return s
  }
  for (const p of draws) {
    for (const [site, logProb] of densityBySite(p.modelTrace, p.logP)) at(site).logP += logProb / draws.length
    for (const [site, logProb] of densityBySite(p.guideTrace, p.logQ)) at(site).logQ += logProb / draws.length
  }
  const model = (draws[0] as Particle).modelTrace.sites
  return [...sums].map(([site, { logP, logQ }]) => {
    const s = model.get(site)
    return { site, observed: s?.type === 'sample' && s.isObserved, logP, logQ, term: logP - logQ }
  })
}

/**
 * Draw a guide S times at fixed parameters and evaluate the model and the guide at each draw: the log importance ratios
 * log p(x, z) - log q(z) and the draws themselves. The model's finite discrete latents are summed out, as in every ELBO
 * estimator, and the guide's log density is the one it declares, which for a guide with an auxiliary enumerated site is the
 * marginal over it, so the ratios are those of the distribution the guide gives the latents. A model whose plates are subsampled gives noisy ratios (the likelihood is a minibatch estimate).
 *
 * @param guide - An automatic guide or a guide written by hand.
 * @param model - The model (the program, closed over its data or given `data`).
 * @param options - The parameters, the key and the number of draws; `bySite` also gives the ELBO site by site.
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
 * // At the exact posterior every draw gives the same ratio, and the two sites' terms add up to it.
 * const { sites } = guideRatios(autoNormal(model), model, { params, key: key(0), draws: 50, bySite: true })
 * sites?.map((s) => [s.site, s.observed]) // => [['m', false], ['y', true]]
 * ```
 */
export function guideRatios<D = void>(
  guide: Model<D>,
  model: Model<D>,
  options: GuideDrawOptions<D> & { readonly bySite?: boolean },
): GuideRatios {
  const n = options.draws ?? DEFAULT_DRAWS
  if (!(Number.isInteger(n) && n >= 2))
    throw new OmaiError('value', 'guideRatios: draws must be an integer of at least 2')
  const data = options.data as D
  const draws: Particle[] = toFlat(arange(n)).map((i) =>
    particle(foldIn(options.key, i), model, guide, data, options.params),
  )
  const first = draws[0] as Particle
  const logP = stack(draws.map((p) => p.logP))
  const logQ = stack(draws.map((p) => p.logQ))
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
    ...(options.bySite === true ? { sites: siteTerms(draws) } : {}),
  }
}

/** A scalar of a tensor as a number (the diagnostics report numbers). */
export const scalarOf = (x: Value): number => item(primalOf(x))
