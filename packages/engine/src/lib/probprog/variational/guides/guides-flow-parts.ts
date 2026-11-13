/**
 * What the normalising-flow guides built on the library's bijectors share: the affine map that ends every flow (a learned
 * location and scale per coordinate), the way a guide reads its layer parameters back from a fitted record, and `flowGuide`,
 * the joint guide of a standard normal over the flat unconstrained latent vector pushed through a stack of layers and that
 * affine map and then onto each site's support. A guide that differs from another only in its layers (the masked
 * autoregressive flow, the spline coupling flow) gives `flowGuide` those and nothing else.
 */

import { OmaiError } from '../../../base/index.ts'
import { bijectors, compose, type Distribution, normal } from '../../../dists/index.ts'
import type { Key } from '../../../random/index.ts'
import {
  add,
  asTensor,
  div,
  full,
  log,
  mul,
  primalOf,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
  zeros,
} from '../../../tensor/index.ts'
import { type Model, param } from '../../primitives.ts'
import { type AutoGuide, type AutoGuideOptions, jointGuide, pushed } from './guides.ts'

/** How a layer builder reads one of its parameters: a `param` site inside a run, the fitted record outside one. */
export type FlowGet = (name: string, init: (k: Key) => Value) => Value

/**
 * The affine map x -> loc + scale x over a vector, with its inverse and the log-determinant sum log scale, which ends a
 * flow guide: the layers act on the standard normal and this puts the result where the posterior is.
 *
 * @param location - The location `[D]`.
 * @param spread - The positive scale `[D]`.
 * @returns The bijector (vector-valued).
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { affineVector } from 'omai-engine/probprog/variational/guides'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(affineVector([1, 2], [2, 4]).forward([1, 1])) // => [3, 6]
 * ```
 */
export function affineVector(location: TensorLike, spread: TensorLike): bijectors.Bijector {
  const loc = asTensor(location)
  const scale = asTensor(spread)
  return bijectors.defineBijector({
    name: 'affineVector',
    inputRank: 1,
    forward: (x) => add(loc, mul(scale, x)),
    inverse: (y) => div(sub(y, loc), scale),
    forwardLogDetJacobian: (x) => add(sum(mul(x, 0), -1), sum(log(scale))),
  })
}

/**
 * A reader of the layer parameters of a fitted flow guide: the primal value of the named entry of the record.
 *
 * @param kind - The guide's name, for the message.
 * @param params - The fitted parameters by name.
 * @returns The reader.
 * @throws OmaiError with code `value` when a parameter is missing.
 * @example
 * ```ts
 * import { flowReader } from 'omai-engine/probprog/variational/guides'
 * import { tensor } from 'omai-engine/tensor'
 * flowReader('autoMafNormal', { a: tensor([1, 2]) })('a', () => tensor(0)).shape // => [2]
 * ```
 */
export function flowReader(kind: string, params: Readonly<Record<string, TensorLike>>): FlowGet {
  return (name) => {
    const v = params[name]
    if (v === undefined) throw new OmaiError('value', `${kind}: no parameter ${name}`)
    return primalOf(asTensor(v)) as Tensor
  }
}

/**
 * The joint guide of a flow: a standard normal over the flat unconstrained latent vector pushed through the layers
 * `layersOf` builds and the affine map `auto_loc`, `auto_scale`, then onto each site's support. The layers read their
 * parameters through the `get` they are given, which makes a `param` site inside a run and reads the record outside it.
 *
 * @param model - The model.
 * @param kind - The guide's name.
 * @param options - Initialisation and initial scale.
 * @param layersOf - The layers for a latent dimension.
 * @returns The guide, of parameters family `flow`.
 * @concept normalizing-flows
 * @example
 * ```ts
 * import { flowGuide } from 'omai-engine/probprog/variational/guides'
 * import { sample, seed, traceOf } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const guide = flowGuide(() => { sample('x', normal(0, 1)) }, 'noLayers', {}, () => [])
 * traceOf(seed(guide, key(0)), undefined).sites.has('auto_scale') // => true
 * ```
 */
export function flowGuide<D = void>(
  model: Model<D>,
  kind: string,
  options: AutoGuideOptions,
  layersOf: (dimension: number, get: FlowGet) => bijectors.Bijector[],
): AutoGuide<D> {
  const s0 = options.initScale ?? 0.1
  const base = (dimension: number): Distribution => compose.independent(normal(zeros([dimension]), 1), 1)
  return jointGuide(
    model,
    kind,
    {
      params: 'flow',
      latent: (D, _sites, init) => {
        const loc = param('auto_loc', init)
        const scale = param('auto_scale', full([D], s0), { support: { kind: 'positive' } })
        const layers = layersOf(D, (name, initial) => param(name, initial))
        return pushed(base(D), bijectors.chain([...layers, affineVector(loc, scale)]))
      },
      fitted: (params, D) => {
        const get = flowReader(kind, params)
        return compose.transformed(base(D), [
          ...layersOf(D, get),
          affineVector(
            get('auto_loc', () => zeros([D])),
            get('auto_scale', () => zeros([D])),
          ),
        ])
      },
      centre: (params) => flowReader(kind, params)('auto_loc', () => zeros([1])),
    },
    options,
  )
}
