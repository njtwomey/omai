/**
 * The masked autoregressive flow (MAF, Papamakarios, Pavlakou and Murray 2017, arXiv:1705.07057) as a guide: a standard
 * normal over the flat unconstrained latent vector pushed through layers whose i-th output is z_i = u_i exp(s_i(z_<i)) +
 * m_i(z_<i), the shift and log-scale of coordinate i being a function of the coordinates before it computed by a MADE network
 * (Germain et al. 2015, masked weights). It is the mirror image of the inverse autoregressive flow of `autoIafNormal`, whose
 * conditioner reads the layer's input: here the conditioner reads the layer's output, so evaluating the density of a point is
 * one pass and drawing a point takes one pass per coordinate. A guide needs the draws and the density of its own draws, so
 * it pays the D passes at every draw; the density comes free from the same passes. The layers start at the identity (the
 * output weights are zero), and the log-scale is bounded, so that a step cannot make a layer's scale overflow (see
 * `autoMafNormal`).
 */

import { OmaiError } from '../../../base/index.ts'
import { bijectors } from '../../../dists/index.ts'
import { type Key, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  exp,
  matmul,
  mul,
  neg,
  sub,
  sum,
  type TensorLike,
  tanh,
  toFlat,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import type { AutoGuide, AutoGuideOptions } from './guides.ts'
import { type FlowGet, flowGuide } from './guides-flow-parts.ts'

/** Options of {@link autoMafNormal}. */
export interface AutoMafOptions extends AutoGuideOptions {
  /** The number of masked autoregressive layers (default 2), the coordinate order reversed between them. */
  readonly numFlows?: number
  /** The width of the hidden layer of each MADE conditioner (default 2 D + 2). */
  readonly hiddenDim?: number
  /**
   * The log-scale of every layer is `scaleBound tanh(raw / scaleBound)`, so a layer multiplies a coordinate by at most
   * `exp(scaleBound)` and at least `exp(-scaleBound)` whatever its weights are (default 3).
   */
  readonly scaleBound?: number
}

/**
 * The log-scale of a conditioner passed through `bound tanh(raw / bound)`: the identity near zero (slope one at the origin),
 * and between `-bound` and `bound` for any input, so its exponential is at most `exp(bound)`. This is what keeps a
 * multiplicative layer from overflowing at a large learning rate: an unbounded log-scale makes the density of a draw
 * `exp` of a network output, and a few steps of Adam are enough to take that to 1e17.
 *
 * @param raw - The unbounded log-scale.
 * @param bound - The bound (positive).
 * @returns The bounded log-scale, differentiable.
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { boundedLogScale } from 'omai-engine/probprog/variational/guides'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(boundedLogScale([0, 100, -100], 3)) // => [0, 3, -3]
 * ```
 */
export function boundedLogScale(raw: TensorLike, bound: number): Value {
  return mul(tanh(div(asTensor(raw), bound)), bound)
}

/**
 * A masked autoregressive flow layer as a bijector, y_i = x_i exp(s_i(y_<i)) + m_i(y_<i) for a conditioner that maps a
 * vector to `{ shift, logScale }` with output i depending only on inputs before i. It is the layer of `bijectors.autoregressive`
 * with the cost of a draw halved: the forward map takes D conditioner passes, and the log-determinant of the same call is read
 * from the last of them (after D - 1 passes every coordinate that any output depends on is final, so the last pass's
 * log-scales are those of the result), where the library's layer would run the D passes again. The last call is remembered by
 * the identity of its input, so the log-determinant at the point that was just drawn costs nothing.
 *
 * @param conditioner - The autoregressive conditioner on `[..., d]`.
 * @returns The bijector (vector-valued; the log-determinant is the sum of the log-scales at y).
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { mafLayer } from 'omai-engine/probprog/variational/guides'
 * import { concat, mul, sliceAxis, toArray, zerosLike } from 'omai-engine/tensor'
 * // m_0 = 0, m_1 = y_0: a shift by the previous coordinate.
 * const shiftByPrevious = (y) => ({ shift: concat([zerosLike(sliceAxis(y, -1, 0, 1)), sliceAxis(y, -1, 0, 1)], -1), logScale: mul(y, 0) })
 * toArray(mafLayer(shiftByPrevious).forward([1, 1])) // => [1, 2]
 * ```
 */
export function mafLayer(conditioner: (y: Value) => bijectors.ShiftLogScale): bijectors.Bijector {
  interface Pass {
    readonly x: Value
    readonly y: Value
    readonly logScale: Value
  }
  let last: Pass | undefined
  const generate = (x: Value): Pass => {
    if (last !== undefined && last.x === x) return last
    const d = x.shape[x.shape.length - 1] ?? 0
    let y: Value = mul(x, 0)
    let logScale: Value = y
    for (let i = 0; i < d; i++) {
      const c = conditioner(y)
      logScale = c.logScale
      y = add(mul(x, exp(c.logScale)), c.shift)
    }
    last = { x, y, logScale }
    return last
  }
  return bijectors.defineBijector({
    name: 'maskedAutoregressive',
    inputRank: 1,
    forward: (x) => generate(x).y,
    inverse: (y) => {
      const { shift, logScale } = conditioner(y)
      return mul(sub(y, shift), exp(neg(logScale)))
    },
    forwardLogDetJacobian: (x) => sum(generate(x).logScale, -1),
    inverseLogDetJacobian: (y) => neg(sum(conditioner(y).logScale, -1)),
  })
}

/**
 * The layers of a masked autoregressive flow guide over `D` coordinates: `numFlows` of them, each followed by the reversal of
 * the coordinates so that the next one conditions the other way round. A one-dimensional latent has none (an autoregressive
 * flow needs a coordinate to condition on) and the guide is the affine map alone. The outputs of the network are divided by its
 * width, so that a step of an optimiser that moves every output weight by the learning rate moves the shift and the log-scale
 * by about the learning rate whatever the width is.
 *
 * @param options - Layers, hidden width and the log-scale bound.
 * @returns A function of the latent dimension and a parameter reader that gives the layers.
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { mafFlowLayers } from 'omai-engine/probprog/variational/guides'
 * import { key } from 'omai-engine/random'
 * // Two layers over three coordinates, each followed by a reversal of the coordinates.
 * mafFlowLayers({ numFlows: 2 })(3, (_name, init) => init(key(0))).length // => 4
 * ```
 */
export function mafFlowLayers(options: AutoMafOptions = {}): (D: number, get: FlowGet) => bijectors.Bijector[] {
  const numFlows = options.numFlows ?? 2
  const bound = options.scaleBound ?? 3
  return (D, get) => {
    const parts: bijectors.Bijector[] = []
    if (D < 2) return parts
    const H = options.hiddenDim ?? 2 * D + 2
    for (let l = 0; l < numFlows; l++) {
      const at = (n: string): string => `auto_flow_${l}_${n}`
      const [m1, m2] = bijectors.madeMasks(D, [H]) as [Value, Value]
      const w1 = get(at('w1'), (k: Key) => mul(normalDraws(k, [D, H]), 1 / Math.sqrt(D)))
      const b1 = get(at('b1'), () => zeros([H]))
      const ws = get(at('shift'), () => zeros([H, D]))
      const wl = get(at('log_scale'), () => zeros([H, D]))
      parts.push(
        mafLayer((y) => {
          const h = tanh(add(matmul(y, mul(w1, m1)), b1))
          return {
            shift: mul(matmul(h, mul(ws, m2)), 1 / H),
            logScale: boundedLogScale(mul(matmul(h, mul(wl, m2)), 1 / H), bound),
          }
        }),
      )
      parts.push(bijectors.permute(toFlat(arange(D - 1, -1, -1))))
    }
    return parts
  }
}

/**
 * A masked autoregressive flow guide: a standard normal over the flat unconstrained latent vector pushed through
 * `numFlows` MAF layers (Papamakarios et al. 2017) and a learned affine map, then onto each site's support. The conditioner of
 * a layer is a MADE network with one hidden layer, so the log density of a draw and the draw come from the same D passes.
 * Compared with {@link autoIafNormal}, whose layers are the same maps read the other way, the first layer represents a
 * curved two-dimensional ridge in one layer and the cost is on the draw (D sequential passes) and not on the density. Parameters:
 * `auto_loc`, `auto_scale` and, per layer, `auto_flow_<l>_w1`, `_b1`, `_shift`, `_log_scale`.
 *
 * Numerical safety, which the RealNVP coupling guide of `autoFlowNormal` lacks (its log-scales are unbounded and a fit at
 * learning rate 0.02 ended at an ELBO of -2.4e17 on a funnel): the layers start at the identity (zero output weights); the
 * log-scale of every layer is bounded to `(-scaleBound, scaleBound)` by a scaled tanh, so a layer cannot scale a coordinate
 * by more than `exp(scaleBound)` (20 at the default 3) whatever its weights; the hidden units are tanh, so the shifts are
 * bounded by the output weights; and the log-determinant is the sum of the same bounded log-scales that the draw used, with
 * no division or logarithm of a learned quantity.
 *
 * @param model - The model.
 * @param options - Layers, hidden width, the log-scale bound, initialisation and initial scale.
 * @returns The guide.
 * @throws OmaiError with code `value` for fewer than one layer.
 * @concept normalizing-flows
 * @reference G. Papamakarios, T. Pavlakou and I. Murray, Masked autoregressive flow for density estimation (NeurIPS 2017), arXiv:1705.07057.
 * @index function Masked autoregressive flow guide (MAF) with bounded log-scales, starting at the identity.
 * @example
 * ```ts
 * import { autoMafNormal, sample, seed, traceOf } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const guide = autoMafNormal(() => { sample('x', normal(0, 1), { sampleShape: [3] }) }, { numFlows: 1 })
 * traceOf(seed(guide, key(0)), undefined).sites.has('auto_flow_0_w1') // => true
 * ```
 */
export function autoMafNormal<D = void>(model: Model<D>, options: AutoMafOptions = {}): AutoGuide<D> {
  if ((options.numFlows ?? 2) < 1) throw new OmaiError('value', 'autoMafNormal: needs at least one layer')
  return flowGuide(model, 'autoMafNormal', options, mafFlowLayers(options))
}
