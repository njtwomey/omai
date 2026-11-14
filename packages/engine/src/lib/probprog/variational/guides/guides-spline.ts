/**
 * The neural spline flow (Durkan, Bekasov, Murray and Papamakarios 2019, arXiv:1906.04032) as a guide: a standard normal
 * over the flat unconstrained latent vector pushed through coupling layers whose transform of the second half of the
 * coordinates is a monotone rational-quadratic spline (Gregory and Delbourgo 1982) with the bin widths, heights and knot
 * derivatives given by a network of the first half. The spline lives on [-bound, bound] and is the identity beyond it, with
 * derivative one at both ends, so the layer is bounded by construction: its output cannot leave the input's range by more than
 * the identity moves it, its slope is bounded below by a floor and above by the network's softplus, and its log-determinant
 * is a finite sum of logarithms of positive quantities. The library's `bijectors.rationalQuadraticCoupling` is the layer; this
 * file chooses its initialisation (the identity), its bounds and the arrangement of layers.
 */

import { OmaiError } from '../../../base/index.ts'
import { bijectors } from '../../../dists/index.ts'
import { type Key, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  arange,
  broadcastTo,
  concat,
  full,
  matmul,
  mul,
  reshape,
  tanh,
  toFlat,
  zeros,
} from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import type { AutoGuide, AutoGuideOptions } from './guides.ts'
import { type FlowGet, flowGuide } from './guides-flow-parts.ts'

/** Options of {@link autoSplineFlowNormal}. */
export interface AutoSplineFlowOptions extends AutoGuideOptions {
  /** The number of coupling layers (default 2), the coordinate order reversed between them. */
  readonly numFlows?: number
  /** The bins of every spline (default 8). */
  readonly bins?: number
  /** The splines act on [-bound, bound] and are the identity outside it (default 4). */
  readonly bound?: number
  /** The width of the hidden layer of each conditioner (default 2 D + 2). */
  readonly hiddenDim?: number
  /** The least share of the interval a bin takes in width and in height (default 1e-3). */
  readonly minBinSize?: number
  /** The least derivative at an interior knot (default 1e-3). */
  readonly minDerivative?: number
}

/**
 * The raw value of an interior knot derivative at which the spline's slope is one: `softplus(raw) + minDerivative = 1`. With
 * equal widths and heights (raw zero) and slope one at every knot the spline is the identity, so a layer started with this
 * derivative and zero widths and heights moves nothing.
 */
const identityDerivative = (minDerivative: number): number => Math.log(Math.expm1(1 - minDerivative))

/**
 * The layers of a spline flow guide over `D` coordinates: `numFlows` coupling layers, each followed by the reversal of the
 * coordinates, the conditioner a one-hidden-layer network from the pass-through half to the spline parameters of the other.
 * A one-dimensional latent has nothing to condition on, so each layer is a spline with parameters of its own. The output of
 * the network is divided by its width, so a step of an optimiser that moves every output weight by the learning rate moves
 * the spline parameters by about the learning rate whatever the width is (without it a width of 32 at a learning rate of 0.02
 * sent the scale of the guide to 0.005 within 200 steps).
 *
 * @param options - Layers, bins, bound, hidden width and the spline's floors.
 * @returns A function of the latent dimension and a parameter reader that gives the layers.
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { splineFlowLayers } from 'omai-engine/probprog/variational/guides'
 * import { key } from 'omai-engine/random'
 * // Two coupling layers over three coordinates, each followed by a reversal of the coordinates.
 * splineFlowLayers({ numFlows: 2, bins: 4 })(3, (_name, init) => init(key(0))).length // => 4
 * ```
 */
export function splineFlowLayers(
  options: AutoSplineFlowOptions = {},
): (D: number, get: FlowGet) => bijectors.Bijector[] {
  const numFlows = options.numFlows ?? 2
  const K = options.bins ?? 8
  const spline = {
    bound: options.bound ?? 4,
    minBinSize: options.minBinSize ?? 1e-3,
    minDerivative: options.minDerivative ?? 1e-3,
  }
  const raw = identityDerivative(spline.minDerivative)
  // One row of spline parameters at the identity: K widths and K heights at zero, K - 1 derivatives at `raw`.
  const identityRow = concat([zeros([2 * K]), full([K - 1], raw)])
  return (D, get) => {
    const parts: bijectors.Bijector[] = []
    for (let l = 0; l < numFlows; l++) {
      const at = (n: string): string => `auto_flow_${l}_${n}`
      if (D < 2) {
        parts.push(
          bijectors.rationalQuadraticSpline(
            {
              widths: get(at('widths'), () => zeros([1, K])),
              heights: get(at('heights'), () => zeros([1, K])),
              derivatives: get(at('derivatives'), () => broadcastTo(full([K - 1], raw), [1, K - 1])),
            },
            spline,
          ),
        )
        continue
      }
      const split = Math.floor(D / 2)
      const rest = D - split
      const H = options.hiddenDim ?? 2 * D + 2
      const out = rest * (3 * K - 1)
      const w1 = get(at('w1'), (k: Key) => mul(normalDraws(k, [split, H]), 1 / Math.sqrt(split)))
      const b1 = get(at('b1'), () => zeros([H]))
      const w2 = get(at('w2'), () => zeros([H, out]))
      const b2 = get(at('b2'), () => reshape(broadcastTo(identityRow, [rest, 3 * K - 1]), [out]))
      parts.push(
        bijectors.rationalQuadraticCoupling(
          split,
          (xa) =>
            bijectors.splineParametersFromVector(add(mul(matmul(tanh(add(matmul(xa, w1), b1)), w2), 1 / H), b2), K),
          spline,
        ),
      )
      parts.push(bijectors.permute(toFlat(arange(D - 1, -1, -1))))
    }
    return parts
  }
}

/**
 * A neural spline flow guide: a standard normal over the flat unconstrained latent vector pushed through `numFlows`
 * rational-quadratic spline coupling layers (Durkan et al. 2019) and a learned affine map, then onto each site's support. The
 * monotone spline of a coordinate has `bins` bins on [-bound, bound] and a conditioner network of the coordinates that pass
 * through sets its widths, heights and knot derivatives, so a layer can bend the conditional distribution of half the
 * coordinates given the other half in ways an affine coupling cannot (a curved ridge, a bimodal conditional). Parameters:
 * `auto_loc`, `auto_scale` and, per layer, `auto_flow_<l>_w1`, `_b1`, `_w2`, `_b2` (and `_widths`, `_heights`,
 * `_derivatives` for a one-dimensional latent).
 *
 * Numerical safety, which the RealNVP coupling guide of `autoFlowNormal` lacks (its log-scales are unbounded and a fit at
 * learning rate 0.02 ended at an ELBO of -2.4e17 on a funnel): every layer starts at the identity (zero output weights, the
 * output bias at equal bins and slope one); a layer maps [-bound, bound] onto itself and is the identity beyond, so its output is
 * bounded by its input's range and no step can make a coordinate larger; the widths and heights are softmax-normalised with a
 * floor, so no bin collapses; the derivatives are softplus plus a floor, so the map stays strictly monotone and its inverse
 * exists; the log-determinant is a sum of logarithms of positive quantities. The only unbounded quantities are the final
 * affine map, as in every guide of the family. The tails are the price: a coordinate beyond `bound` standard deviations of
 * the base is not bent, so a guide for a posterior with tails heavier than that gets them from the affine scale alone.
 *
 * @param model - The model.
 * @param options - Layers, bins, bound, hidden width, floors, initialisation and initial scale.
 * @returns The guide.
 * @throws OmaiError with code `value` for fewer than one layer or fewer than two bins.
 * @concept normalizing-flows
 * @reference C. Durkan, A. Bekasov, I. Murray and G. Papamakarios, Neural spline flows (NeurIPS 2019), arXiv:1906.04032.
 * @index function Neural spline flow guide: rational-quadratic spline coupling layers, bounded, starting at the identity.
 * @example
 * ```ts
 * import { autoSplineFlowNormal, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const guide = autoSplineFlowNormal(() => { sample('x', normal(0, 1), { sampleShape: [2] }) }, { numFlows: 1, bins: 4 })
 * traceOf(seed(guide, key(0)), undefined).sites.get('auto_flow_0_b2')?.value.shape // => [11]
 * ```
 */
export function autoSplineFlowNormal<D = void>(model: Model<D>, options: AutoSplineFlowOptions = {}): AutoGuide<D> {
  if ((options.numFlows ?? 2) < 1) throw new OmaiError('value', 'autoSplineFlowNormal: needs at least one layer')
  if ((options.bins ?? 8) < 2) throw new OmaiError('value', 'autoSplineFlowNormal: needs at least two bins')
  return flowGuide(model, 'autoSplineFlowNormal', options, splineFlowLayers(options))
}
