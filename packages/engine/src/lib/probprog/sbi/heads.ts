/**
 * The families a neural posterior can take for the parameters given what the network says about an observation: one
 * Gaussian (mean and covariance) or a mixture of Gaussians (a mixture density network, Bishop 1994), each with a full or
 * a diagonal covariance. A head says how many numbers the network must put out, scores standardised parameters under
 * them, and reads the law at one observation for drawing and for its moments. `posteriorHeads` is the table.
 */

import { OmaiError } from '../../base/index.ts'
import { bijectors, compose, multivariateNormal, normal } from '../../dists/index.ts'
import { categorical, foldIn, type Key, normal as noise } from '../../random/index.ts'
import { choice, defaults, dict, int, type OptionTable, optionTable } from '../../space/index.ts'
import {
  add,
  eye,
  matmul,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  softmax,
  softplus,
  sub,
  sum,
  swapaxes,
  type Tensor,
  take,
  type Value,
  zeros,
} from '../../tensor/index.ts'

/** The law a head gives at one observation, over the standardised parameters. */
export interface HeadLaw {
  /** The mixture weights `[K]` (one for a single Gaussian). */
  readonly weights: Tensor
  /** The component means `[K, d]`. */
  readonly means: Tensor
  /** The lower Cholesky factors of the component covariances `[K, d, d]`. */
  readonly scaleTrils: Tensor
  /** `n` draws `[n, d]`. */
  sample(key: Key, n: number): Tensor
  /** The mean `[d]` and covariance `[d, d]` of the whole mixture. */
  moments(): { readonly mean: Tensor; readonly covariance: Tensor }
}

/** A family for the parameters given the network's output. */
export interface PosteriorHead {
  readonly name: string
  /** The number of network outputs for `d` parameters. */
  outputs(d: number): number
  /** `log q(z)` `[n]` of rows `z` `[n, d]` under the outputs `out` `[n, outputs(d)]`; differentiable in `out`. */
  logProb(out: Value, z: Value, d: number): Value
  /** The law at one observation from its outputs `[outputs(d)]`. */
  law(out: Value, d: number): HeadLaw
}

/** What a head can represent, for selectors. */
export interface HeadProperties {
  /** More than one mode. */
  readonly multimodal: boolean
}

interface Components {
  readonly logits: Value
  readonly means: Value
  readonly trils: Value
  /** The scales `[n, K, d]` of diagonal factors. */
  readonly scales?: Value
}

/**
 * The components of a batch of outputs `[n, w]`: `[n, K]` logits, `[n, K, d]` means and `[n, K, d, d]` factors. A
 * diagonal factor is the softplus of the raw scales on the diagonal; a full one the library's lower-Cholesky map.
 */
function componentsOf(out: Value, d: number, k: number, full: boolean, mixture: boolean): Components {
  const n = out.shape[0] ?? 0
  const logits = mixture ? sliceAxis(out, 1, 0, k) : zeros([n, 1])
  const rest = mixture ? sliceAxis(out, 1, k, out.shape[1] ?? 0) : out
  const size = full ? d + (d * (d + 1)) / 2 : 2 * d
  const block = reshape(rest, [n, k, size])
  const means = sliceAxis(block, 2, 0, d)
  const raw = sliceAxis(block, 2, d, size)
  if (full) return { logits, means, trils: bijectors.lowerCholesky().forward(raw) }
  const scales = softplus(raw)
  // The identity times a column of scales is the diagonal matrix of them, for every row and component at once.
  return { logits, means, trils: mul(eye(d), reshape(scales, [n, k, d, 1])), scales }
}

function lawOf(c: Components): HeadLaw {
  const k = c.means.shape[1] ?? 1
  const d = c.means.shape[2] ?? 1
  const weights = primalOf(reshape(softmax(c.logits, 1), [k]))
  const means = primalOf(reshape(c.means, [k, d]))
  const trils = primalOf(reshape(c.trils, [k, d, d]))
  return {
    weights,
    means,
    scaleTrils: trils,
    sample: (key, n) => {
      const eps = reshape(noise(foldIn(key, 1), [n, d]), [n, d, 1])
      const which = categorical(foldIn(key, 0), weights, [n])
      const chosen = take(trils, which, 0)
      return primalOf(add(take(means, which, 0), reshape(matmul(chosen, eps), [n, d])))
    },
    moments: () => {
      const w = reshape(weights, [k, 1])
      const mean = sum(mul(w, means), 0)
      const centred = reshape(sub(means, mean), [k, d, 1])
      const within = matmul(trils, swapaxes(trils, 1, 2))
      const between = matmul(centred, swapaxes(centred, 1, 2))
      const covariance = sum(mul(reshape(weights, [k, 1, 1]), add(within, between)), 0)
      return { mean: primalOf(mean), covariance: primalOf(covariance) }
    },
  }
}

function makeHead(k: number, full: boolean, mixture: boolean): PosteriorHead {
  const size = (d: number): number => (full ? d + (d * (d + 1)) / 2 : 2 * d)
  const outputs = (d: number): number => (mixture ? k + k * size(d) : size(d))
  const checked = (out: Value, d: number): void => {
    if (out.shape.length !== 2 || out.shape[1] !== outputs(d))
      throw new OmaiError('shape', `posterior head: the network must put out [n, ${outputs(d)}]`, {
        shape: [...out.shape],
      })
  }
  return {
    name: mixture ? 'mixture' : 'gaussian',
    outputs,
    logProb: (out, z, d) => {
      checked(out, d)
      const c = componentsOf(out, d, k, full, mixture)
      const n = out.shape[0] ?? 0
      // One Gaussian has no component axis: the factors are [n, d, d], which is also the cheaper solve.
      const drop = (v: Value, shape: readonly number[]): Value => (mixture ? v : reshape(v, shape))
      const means = drop(c.means, [n, d])
      const component =
        c.scales === undefined
          ? multivariateNormal(means, { scaleTril: drop(c.trils, [n, d, d]) })
          : compose.independent(normal(means, drop(c.scales, [n, d])), 1)
      if (!mixture) return component.logProb(z)
      return compose.mixtureSameFamily({ logits: c.logits }, component).logProb(z)
    },
    law: (out, d) => {
      const row = reshape(out, [1, outputs(d)])
      return lawOf(componentsOf(row, d, k, full, mixture))
    },
  }
}

const covariance = choice(['full', 'diagonal'], {
  default: 'full',
  label: 'covariance',
  description: 'full covariances follow parameters that move together; diagonal ones are cheaper',
})

/**
 * The posterior families of a neural posterior as one slot: `gaussian` (one Gaussian) and `mixture` (a mixture density
 * network of several).
 *
 * @index table Posterior families of a neural posterior: Gaussian or mixture density network.
 * @example
 * ```ts
 * import { posteriorHeads } from 'omai-engine/probprog/sbi'
 * posteriorHeads.make({ kind: 'mixture', components: 3, covariance: 'diagonal' }).outputs(2) // => 15
 * posteriorHeads.make({ kind: 'gaussian' }).outputs(2) // => 5
 * ```
 */
export const posteriorHeads: OptionTable<PosteriorHead, HeadProperties> = optionTable(
  {
    mixture: {
      description: 'a mixture density network: several Gaussians, so the posterior may have several modes',
      space: dict({ components: int(1, 30, { default: 4, label: 'components' }), covariance }),
      properties: { multimodal: true },
      make: (knobs) => {
        const k = { ...(defaults(dict({ components: int(1, 30, { default: 4 }), covariance })) as object), ...knobs }
        const { components, covariance: c } = k as { components: number; covariance: string }
        return makeHead(components, c === 'full', true)
      },
    },
    gaussian: {
      description: 'one Gaussian',
      space: dict({ covariance }),
      properties: { multimodal: false },
      make: (knobs) => makeHead(1, (knobs['covariance'] ?? 'full') === 'full', false),
    },
  },
  {},
)
