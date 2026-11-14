/**
 * The semi-implicit variational family (Yin and Zhou 2018, arXiv:1805.11183) as a guide: the density of the flat unconstrained
 * latent vector is a mixture of Gaussians with a continuous mixing distribution, q(z) = E over psi ~ q(psi) of
 * N(z; mu(psi), Sigma), where psi = g(eps) is a learned map of noise (a small network). The mixture has no density in closed
 * form, and a posterior with several modes, skew or correlation that no single Gaussian has can be a mixture of Gaussians of
 * a moving mean. The ELBO needs log q(z), which is not available, so the guide scores a surrogate, the semi-implicit lower
 * bound: the draw z comes from psi_0, and its log density is that of the mixture of the K + 1 Gaussians of psi_0 and K further
 * independent draws psi_1 .. psi_K, log of the mean of N(z; mu(psi_k), Sigma). The objective is E[log p(x, z) - log q_K(z)],
 * which is below the ELBO for every K, rises with K and reaches the ELBO as K goes to infinity (Yin and Zhou, Proposition 1).
 */

import { OmaiError } from '../../../base/index.ts'
import { type Distribution, defineDistribution, unavailable } from '../../../dists/index.ts'
import { foldIn, type Key, key as makeKey, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  div,
  expandDims,
  full,
  log,
  logsumexp,
  matmul,
  mean,
  mul,
  primalOf,
  square,
  sub,
  sum,
  take,
  tanh,
  type Value,
  variance,
  zeros,
} from '../../../tensor/index.ts'
import { type Model, param } from '../../primitives.ts'
import { type AutoGuide, type AutoGuideOptions, jointGuide } from './guides.ts'
import { type FlowGet, flowReader } from './guides-flow-parts.ts'

/** The mixing network of a semi-implicit guide: `mlp` (one tanh hidden layer) or `linear`. */
export type SemiImplicitMixing = 'mlp' | 'linear'

/** Options of {@link autoSemiImplicit}. */
export interface AutoSemiImplicitOptions extends AutoGuideOptions {
  /** K, the further draws of the mixing variable in the bound (default 10): 0 scores the conditional density, more is tighter. */
  readonly inner?: number
  /** The map from noise to the mean of the Gaussian (default `mlp`; `linear` makes q a Gaussian with a full-rank covariance). */
  readonly mixing?: SemiImplicitMixing
  /** The dimension of the noise (default the latent dimension). */
  readonly noiseDim?: number
  /** The width of the hidden layer of the `mlp` map (default 16). */
  readonly hiddenDim?: number
  /**
   * The spread of the mixing map at the start: its output weights are normal with this standard deviation over the square root
   * of their fan-in (default 1). The mixture has to be wide enough at the start for the fit to find the modes; with 50 inner
   * draws and 16 particles the bimodal test found both at 0.3, 1 and 3, and with 20 inner draws, 8 particles and no averaging
   * a start at 0.3 ended in one mode.
   */
  readonly mixingScale?: number
}

/** log N(z; mu, diag(scale^2)) summed over the last axis (`mu` may carry leading axes that `z` is broadcast over). */
function logGaussian(z: Value, mu: Value, scale: Value): Value {
  const d = z.shape[z.shape.length - 1] ?? 1
  const t = div(sub(z, mu), scale)
  return sub(sum(mul(square(t), -0.5), -1), add(sum(log(scale)), 0.5 * d * Math.log(2 * Math.PI)))
}

/**
 * The semi-implicit distribution of a latent vector `[D]`: a draw is `z = mean(eps_0) + scale xi`, with `K` further noise draws
 * scoring it. `mean` maps noise `[..., E]` to the mean `[..., D]`.
 */
function semiImplicit(
  D: number,
  E: number,
  K: number,
  mapMean: (eps: Value) => Value,
  scale: Value,
  loc: Value,
): Distribution {
  let last: { readonly z: Value; readonly mu: Value } | undefined
  const means = (eps: Value): Value => add(mapMean(eps), loc)
  const logDensity = (z: Value, mu: Value): Value =>
    sub(logsumexp(logGaussian(expandDims(z, 0), mu, scale), 0), Math.log(K + 1))
  const noise = (k: Key, shape: readonly number[]): Value => normalDraws(k, [K + 1, ...shape, E])
  const draw = (k: Key, shape: readonly number[]): Value => {
    const mu = means(noise(foldIn(k, 0), shape))
    const z = add(take(mu, 0), mul(scale, normalDraws(foldIn(k, 1), [...shape, D])))
    last = { z, mu }
    return z
  }
  // A point that no draw of this distribution produced is scored with K + 1 fresh draws from a fixed key.
  const fresh = (z: Value): Value => means(noise(makeKey(0x51ed), z.shape.slice(0, -1)))
  const estimate = (f: (z: Value) => Value): Value => f(primalOf(draw(makeKey(0x0e57), [512])))
  return defineDistribution({
    name: 'semiImplicit',
    params: { loc, scale },
    support: { kind: 'real' },
    batchShape: [],
    eventShape: [D],
    logProb: (z) => logDensity(z, last !== undefined && last.z === z ? last.mu : fresh(z)),
    rsample: draw,
    mean: () => estimate((z) => mean(z, 0)),
    variance: () => estimate((z) => variance(z, 0)),
    mode: () => estimate((z) => mean(z, 0)),
    entropy: () => unavailable('semiImplicit', 'entropy (the density is a mixture with a continuous mixing variable)'),
  })
}

/** The layers of the mixing map, read through `get`. */
function mixingMap(
  mixing: SemiImplicitMixing,
  D: number,
  E: number,
  H: number,
  spread: number,
  get: FlowGet,
): (eps: Value) => Value {
  if (mixing === 'linear') {
    const w = get('auto_flow_0_w', (k) => mul(normalDraws(k, [E, D]), spread / Math.sqrt(E)))
    return (eps) => matmul(eps, w)
  }
  const w1 = get('auto_flow_0_w1', (k) => mul(normalDraws(k, [E, H]), 1 / Math.sqrt(E)))
  const b1 = get('auto_flow_0_b1', () => zeros([H]))
  const w2 = get('auto_flow_0_w2', (k) => mul(normalDraws(k, [H, D]), spread / Math.sqrt(H)))
  return (eps) => matmul(tanh(add(matmul(eps, w1), b1)), w2)
}

/**
 * A semi-implicit guide: a Gaussian with a learned scale whose mean is a learned function of noise,
 * z = loc + g(eps) + scale xi, over the flat unconstrained latent vector, then onto each site's support. The distribution of z
 * is the mixture of Gaussians over the distribution of g(eps), which can have several modes, skew and correlations that
 * a Gaussian lacks; the price is that its density is not available, and the guide scores the K-sample semi-implicit bound of
 * Yin and Zhou (2018): log of the mean of the Gaussian densities at z of the mean that produced it and `inner` further draws of
 * the noise. The objective is below the ELBO of the guide for every K, rises with K, and equals the ELBO as K goes to infinity;
 * with `inner` 0 it is the ELBO of the conditional Gaussian (which pulls every component to a mode), and it is the plain
 * Gaussian's ELBO again when the mixing map is zero. Parameters: `auto_loc`, `auto_scale`, and `auto_flow_0_w1`, `_b1`, `_w2`
 * (the `mlp` map) or `auto_flow_0_w` (the `linear` map).
 *
 * @param model - The model.
 * @param options - The number of inner draws, the mixing map and its sizes, initialisation and initial scale.
 * @returns The guide.
 * @throws OmaiError with code `value` for a negative number of inner draws or fewer than one noise dimension.
 * @concept variational-inference
 * @reference M. Yin and M. Zhou, Semi-implicit variational inference (ICML 2018), arXiv:1805.11183.
 * @index function Semi-implicit guide: Gaussian with a learned mixture of means, K-sample bound.
 * @example
 * ```ts
 * import { autoSemiImplicit, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const guide = autoSemiImplicit(() => { sample('x', normal(0, 1)) }, { inner: 5 })
 * traceOf(seed(guide, key(0)), undefined).sites.get('auto_flow_0_w2')?.value.shape // => [16, 1]
 * ```
 */
export function autoSemiImplicit<D = void>(model: Model<D>, options: AutoSemiImplicitOptions = {}): AutoGuide<D> {
  const K = options.inner ?? 10
  const mixing = options.mixing ?? 'mlp'
  const H = options.hiddenDim ?? 16
  const s0 = options.initScale ?? 0.1
  const spread = options.mixingScale ?? 1
  if (!Number.isInteger(K) || K < 0)
    throw new OmaiError('value', 'autoSemiImplicit: inner must be a non-negative integer')
  if (options.noiseDim !== undefined && !(Number.isInteger(options.noiseDim) && options.noiseDim >= 1))
    throw new OmaiError('value', 'autoSemiImplicit: the noise needs at least one dimension')
  return jointGuide(
    model,
    'autoSemiImplicit',
    {
      params: 'flow',
      latent: (D, _sites, init) => {
        const loc = param('auto_loc', init)
        const scale = param('auto_scale', full([D], s0), { support: { kind: 'positive' } })
        const map = mixingMap(mixing, D, options.noiseDim ?? D, H, spread, (name, initial) => param(name, initial))
        return semiImplicit(D, options.noiseDim ?? D, K, map, scale, loc)
      },
      fitted: (params, D) => {
        const get = flowReader('autoSemiImplicit', params)
        const map = mixingMap(mixing, D, options.noiseDim ?? D, H, spread, get)
        return semiImplicit(
          D,
          options.noiseDim ?? D,
          K,
          map,
          get('auto_scale', () => zeros([D])),
          get('auto_loc', () => zeros([D])),
        )
      },
      centre: (params) => flowReader('autoSemiImplicit', params)('auto_loc', () => zeros([1])),
    },
    options,
  )
}
