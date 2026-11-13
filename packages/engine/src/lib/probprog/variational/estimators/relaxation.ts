/**
 * Relaxing the discrete sites of a program: the continuous relaxations of Bernoulli and one-hot categorical sites that make a
 * discrete draw differentiable in its logits (Maddison, Mnih and Teh 2017, the Concrete distribution; Jang, Gu and Poole 2017,
 * Gumbel-softmax), and the straight-through form that draws the hard value and passes the relaxed gradient (Bengio, Leonard and
 * Courville 2013). The relaxation is a handler. For the Concrete relaxation it replaces the distribution of the named sites, in the
 * guide and in the model, by the relaxed one of the same logits at a temperature, so the guide draws a point of the simplex (or
 * of (0, 1)), the model scores that point under the Concrete prior and the likelihood sees it through whatever smooth function
 * of the site's value the model computes: the objective is the ELBO of the relaxed model, a lower bound on the evidence of the
 * relaxed model and not on the original one. For straight-through only the guide's sites change: the draw is hard, the density
 * is the discrete one, so the value of the estimate is the ELBO of the discrete guide and only the gradient is relaxed (and
 * biased).
 */

import { OmaiError } from '../../../base/index.ts'
import {
  bernoulli,
  type Distribution,
  defineDistribution,
  oneHotCategorical,
  relaxedBernoulli,
  relaxedOneHotCategorical,
} from '../../../dists/index.ts'
import type { Key } from '../../../random/index.ts'
import { add, argmax, cast, greater, oneHot, stopGradient, sub, type Value } from '../../../tensor/index.ts'
import { expandDistribution, unexpanded } from '../../_expand.ts'
import { handle, type SampleSite } from '../../handlers.ts'
import type { Model } from '../../primitives.ts'

/** How a discrete site is relaxed. */
export type Relaxation = 'concrete' | 'straightThrough'

/**
 * The families of discrete site that have a relaxation.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { RELAXABLE } from 'omai-engine/probprog'
 * RELAXABLE // => ['bernoulli', 'oneHotCategorical']
 * ```
 */
export const RELAXABLE: readonly string[] = ['bernoulli', 'oneHotCategorical']

/**
 * The family of a site's distribution under any plate broadcasting.
 *
 * @param site - A recorded sample site.
 * @returns The name of the family (`bernoulli`, `categorical`, ...).
 * @concept variational-inference
 * @example
 * ```ts
 * import { familyOfSite, plate, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { bernoulli } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const t = traceOf(seed(() => plate('n', 3, () => sample('c', bernoulli({ probs: 0.3 }))), key(0)), undefined)
 * const site = t.sites.get('c')
 * site?.type === 'sample' ? familyOfSite(site) : '' // => 'bernoulli'
 * ```
 */
export const familyOfSite = (site: Pick<SampleSite, 'fn'>): string => unexpanded(site.fn).name

/**
 * The relaxed form of a discrete distribution: the Concrete distribution of the same logits at a temperature (a binary
 * Concrete for a Bernoulli, a Gumbel-softmax for a one-hot categorical), or, for `straightThrough`, a distribution whose
 * draws are the hard values (exactly 0 or 1, one-hot) with the gradient of the relaxed draw and whose density is the discrete
 * distribution's.
 *
 * @param fn - A Bernoulli or one-hot categorical distribution (under any plate broadcasting).
 * @param temperature - The temperature (positive); small is close to discrete and has a noisy gradient.
 * @param mode - `concrete` or `straightThrough`.
 * @returns The distribution, broadcast to the batch shape of `fn`.
 * @throws OmaiError with code `value` for any other family.
 * @concept variational-inference
 * @example
 * ```ts
 * import { relaxedDistribution } from 'omai-engine/probprog'
 * import { bernoulli } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const d = relaxedDistribution(bernoulli({ probs: 0.3 }), 0.5, 'straightThrough')
 * [d.rsample(key(0), [3]).shape, d.name] // => [[3], 'straightThrough(relaxedBernoulli)']
 * ```
 */
export function relaxedDistribution(fn: Distribution, temperature: number, mode: Relaxation): Distribution {
  const base = unexpanded(fn)
  const logits = base.params['logits']
  if (logits === undefined || !RELAXABLE.includes(base.name))
    throw new OmaiError(
      'value',
      `relaxation: no relaxed form of a ${base.name} distribution (bernoulli and oneHotCategorical have one)`,
    )
  const binary = base.name === 'bernoulli'
  const soft = binary ? relaxedBernoulli(temperature, { logits }) : relaxedOneHotCategorical(temperature, { logits })
  if (mode === 'concrete') return expandDistribution(soft, fn.batchShape)
  const hard = binary ? bernoulli({ logits }) : oneHotCategorical({ logits })
  // The value is exactly the hard draw (the relaxed draw minus itself is exactly zero) and its derivative is the relaxed draw's.
  const through = (key: Key, shape: readonly number[]): Value => {
    const draw = soft.rsample(key, shape)
    const picked = binary
      ? cast(greater(stopGradient(draw), 0.5), 'float64')
      : oneHot(cast(argmax(stopGradient(draw), -1), 'int32'), draw.shape[draw.shape.length - 1] ?? 0)
    return add(picked, sub(draw, stopGradient(draw)))
  }
  const st = defineDistribution({
    name: `straightThrough(${soft.name})`,
    params: hard.params,
    support: hard.support,
    batchShape: hard.batchShape,
    eventShape: hard.eventShape,
    logProb: (x) => hard.logProb(x),
    rsample: through,
    mean: () => hard.mean(),
    variance: () => hard.variance(),
    mode: () => hard.mode(),
    entropy: () => hard.entropy(),
  })
  return expandDistribution(st, fn.batchShape)
}

/** Options of {@link relaxSites}. */
export interface RelaxSitesOptions {
  /** The sites to relax, by name. */
  readonly sites: ReadonlySet<string>
  /** The temperature of the relaxed distributions. */
  readonly temperature: number
  /** `concrete` or `straightThrough`. */
  readonly mode: Relaxation
}

/**
 * A program with the named discrete sites relaxed: wherever one of them draws or is scored, its distribution is the relaxed one
 * ({@link relaxedDistribution}). Observed sites are not touched. Apply it to the guide and, for the Concrete relaxation, to the
 * model, so both sides of the ELBO see the same relaxed site.
 *
 * @param program - The model or the guide.
 * @param options - The sites, the temperature and the mode.
 * @returns The relaxed program.
 * @concept variational-inference
 * @example
 * ```ts
 * import { relaxSites, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { bernoulli } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const program = relaxSites(() => { sample('c', bernoulli({ probs: 0.3 })) }, { sites: new Set(['c']), temperature: 0.5, mode: 'concrete' })
 * const draw = traceOf(seed(program, key(0)), undefined).sites.get('c')
 * draw?.type === 'sample' ? draw.fn.name : '' // => 'relaxedBernoulli'
 * ```
 */
export function relaxSites<D = void>(program: Model<D>, options: RelaxSitesOptions): Model<D> {
  return handle(program, () => ({
    process: (msg) => {
      if (msg.type !== 'sample' || msg.isObserved || msg.isFactor || msg.fn === undefined) return
      if (!options.sites.has(msg.name)) return
      msg.fn = relaxedDistribution(msg.fn, options.temperature, options.mode)
    },
  }))
}
