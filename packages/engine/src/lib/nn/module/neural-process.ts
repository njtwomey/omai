/**
 * Neural processes (Garnelo et al., 2018; Kim et al., 2019): models that map a context set of input-output pairs to a
 * predictive distribution at new inputs, trained over many functions so that fitting a new function is one forward
 * pass. The encoder turns each context pair into a vector; the vectors are averaged (the conditional neural process) or
 * read through attention by each target input (the attentive variant); the decoder maps a target input and its
 * representation to a Gaussian mean and standard deviation. An optional latent variable, drawn from a Gaussian
 * conditioned on the context, makes the predictions at different targets correlated (the latent neural process).
 */

import { OmaiError } from '../../base/index.ts'
import { klDivergence, normal as normalDist } from '../../dists/index.ts'
import { foldIn, type Key, normal as normalDraw } from '../../random/index.ts'
import {
  add,
  asTensor,
  broadcastTo,
  concat,
  mean,
  mul,
  reshape,
  sigmoid,
  sliceAxis,
  softplus,
  sum,
  type TensorLike,
  treeCount,
  type Value,
} from '../../tensor/index.ts'
import { scaledDotProductAttention } from '../functional/attention.ts'
import { mlp, type Sequential } from './containers.ts'
import type { Module, Params } from './module.ts'

/** A set of input-output pairs: `x` is `[n, xDim]` and `y` is `[n, yDim]`, or both carry a leading batch axis of tasks. */
export interface PointSet {
  readonly x: TensorLike
  readonly y: TensorLike
}

/** The predictive Gaussian of a neural process at the target inputs: `[m, yDim]`, or `[b, m, yDim]` for batched tasks. */
export interface NeuralProcessPrediction {
  readonly mean: Value
  readonly std: Value
}

/** The Gaussian over the latent variable given a point set: `[z]`, or `[b, z]` for batched tasks. */
export interface LatentDistribution {
  readonly mean: Value
  readonly std: Value
}

/** The options of {@link neuralProcess}. */
export interface NeuralProcessOptions {
  /** The input width. */
  readonly xDim: number
  /** The output width. */
  readonly yDim: number
  /** The hidden widths of the encoder and decoder, one number for two layers of that width (default 64). */
  readonly hidden?: number | readonly number[]
  /** The width of the representation of a pair and of a task (default the first hidden width). */
  readonly representation?: number
  /** Average the representations of the context (default) or let each target attend to them. */
  readonly aggregate?: 'mean' | 'attention'
  /** The width of the latent variable; 0 or absent is the conditional neural process, without one. */
  readonly latent?: number
  /** The least predicted standard deviation, which keeps the likelihood bounded (default 0.01). */
  readonly minStd?: number
  /** The hidden activation (default ReLU). */
  readonly activation?: () => Module
  /** The initialisation key. */
  readonly key?: Key
}

/** What {@link NeuralProcess.apply} may be given besides the sets. */
export interface NeuralProcessApplyOptions {
  /** A latent sample `[z]` or `[b, z]` to decode with (latent models); default is drawn from the context's Gaussian. */
  readonly z?: Value
  /** A key to draw the latent sample with; without it a latent model decodes with the mean of its Gaussian. */
  readonly key?: Key
}

const promote = (v: Value): { readonly value: Value; readonly batched: boolean } =>
  v.shape.length === 2 ? { value: reshape(v, [1, ...v.shape]), batched: false } : { value: v, batched: true }

/**
 * A neural process: an encoder, an aggregator, an optional latent variable and a decoder. The parameters live outside
 * the object, in `params`, and `apply` takes them, so `grad` and optimisers work on them directly.
 *
 * @example
 * ```ts
 * import { NeuralProcess } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const model = new NeuralProcess({ xDim: 1, yDim: 1, hidden: 8, key: key(0) })
 * const context = { x: [[0], [1]], y: [[0], [1]] }
 * model.apply(model.params, context, [[0.5], [2], [3]]).mean.shape // => [3, 1]
 * ```
 */
export class NeuralProcess {
  readonly xDim: number
  readonly yDim: number
  readonly representation: number
  readonly aggregate: 'mean' | 'attention'
  readonly latentDim: number
  readonly minStd: number
  readonly encoder: Sequential
  readonly decoder: Sequential
  /** Embeds inputs into queries and keys (the attentive variant only). */
  readonly keyNet: Sequential | undefined
  /** Maps the mean representation to the latent Gaussian (latent models only). */
  readonly latentNet: Sequential | undefined

  constructor(options: NeuralProcessOptions) {
    const { xDim, yDim } = options
    if (!(Number.isInteger(xDim) && xDim >= 1 && Number.isInteger(yDim) && yDim >= 1)) {
      throw new OmaiError('value', 'neuralProcess: xDim and yDim must be positive integers')
    }
    const hidden = typeof options.hidden === 'number' ? [options.hidden, options.hidden] : (options.hidden ?? [64, 64])
    const r = options.representation ?? hidden[0] ?? 64
    this.xDim = xDim
    this.yDim = yDim
    this.representation = r
    this.aggregate = options.aggregate ?? 'mean'
    this.latentDim = options.latent ?? 0
    this.minStd = options.minStd ?? 0.01
    const act = options.activation === undefined ? {} : { activation: options.activation }
    const at = (i: number): { key?: Key } => (options.key === undefined ? {} : { key: foldIn(options.key, i) })
    this.encoder = mlp([xDim + yDim, ...hidden, r], { ...act, ...at(0) })
    this.decoder = mlp([xDim + r + this.latentDim, ...hidden, 2 * yDim], { ...act, ...at(1) })
    this.keyNet = this.aggregate === 'attention' ? mlp([xDim, ...hidden, r], { ...act, ...at(2) }) : undefined
    this.latentNet = this.latentDim > 0 ? mlp([r, r, 2 * this.latentDim], { ...act, ...at(3) }) : undefined
  }

  /** The parameters of every part, keyed by part. */
  get params(): Params {
    return {
      encoder: this.encoder.params,
      decoder: this.decoder.params,
      ...(this.keyNet === undefined ? {} : { keys: this.keyNet.params }),
      ...(this.latentNet === undefined ? {} : { latent: this.latentNet.params }),
    }
  }

  /** The number of parameters. */
  parameterCount(): number {
    return treeCount(this.params)
  }

  private encodePairs(params: Params, set: PointSet): { r: Value; x: Value; batched: boolean } {
    const { value: x, batched } = promote(asTensor(set.x) as Value)
    const y = promote(asTensor(set.y) as Value).value
    if ((x.shape[2] ?? 0) !== this.xDim || (y.shape[2] ?? 0) !== this.yDim || x.shape[1] !== y.shape[1]) {
      throw new OmaiError('shape', `neuralProcess: expected x [n, ${this.xDim}] and y [n, ${this.yDim}] of one length`)
    }
    if ((x.shape[1] ?? 0) < 1) throw new OmaiError('shape', 'neuralProcess: a point set needs at least one pair')
    return { r: this.encoder.apply(params['encoder'] as Params, concat([x, y], -1)), x, batched }
  }

  /**
   * The Gaussian over the latent variable given a point set (latent models): the mean representation of the pairs read
   * through a network into a mean and a standard deviation, `0.1 + 0.9 sigmoid(.)` as in Garnelo et al.
   *
   * @param params - The parameters.
   * @param set - The pairs the Gaussian is conditioned on.
   * @returns The mean and standard deviation of the latent variable.
   * @throws OmaiError with code `value` for a model without a latent variable.
   */
  latentDistribution(params: Params, set: PointSet): LatentDistribution {
    if (this.latentNet === undefined) throw new OmaiError('value', 'neuralProcess: this model has no latent variable')
    const { r, batched } = this.encodePairs(params, set)
    const out = this.latentNet.apply(params['latent'] as Params, mean(r, 1))
    const z = this.latentDim
    const m = sliceAxis(out, -1, 0, z)
    const s = add(mul(sigmoid(sliceAxis(out, -1, z, 2 * z)), 0.9), 0.1)
    return batched ? { mean: m, std: s } : { mean: reshape(m, [z]), std: reshape(s, [z]) }
  }

  /**
   * The predictive Gaussian at the target inputs given the context.
   *
   * @param params - The parameters.
   * @param context - The context pairs.
   * @param targets - The target inputs `[m, xDim]` (or `[b, m, xDim]`).
   * @param options - A latent sample, or a key to draw one.
   * @returns The mean and standard deviation of every target output.
   * @throws OmaiError with code `shape` for sets of the wrong width or an empty context.
   */
  apply(
    params: Params,
    context: PointSet,
    targets: TensorLike,
    options: NeuralProcessApplyOptions = {},
  ): NeuralProcessPrediction {
    const { r, x: cx, batched } = this.encodePairs(params, context)
    const tx = promote(asTensor(targets) as Value).value
    if ((tx.shape[2] ?? 0) !== this.xDim)
      throw new OmaiError('shape', `neuralProcess: targets must be [m, ${this.xDim}]`)
    const b = tx.shape[0] ?? 1
    const m = tx.shape[1] ?? 1
    const rep = this.representation
    let represented: Value
    if (this.keyNet === undefined) {
      represented = broadcastTo(reshape(mean(r, 1), [b, 1, rep]), [b, m, rep])
    } else {
      const keys = params['keys'] as Params
      represented = scaledDotProductAttention(this.keyNet.apply(keys, tx), this.keyNet.apply(keys, cx), r)
    }
    const parts = [tx, represented]
    if (this.latentNet !== undefined) {
      let z = options.z === undefined ? undefined : promote2(options.z)
      if (z === undefined) {
        const q = this.latentDistribution(params, context)
        const qm = promote2(q.mean)
        const qs = promote2(q.std)
        z = options.key === undefined ? qm : add(qm, mul(qs, normalDraw(options.key, qm.shape)))
      }
      parts.push(broadcastTo(reshape(z, [b, 1, this.latentDim]), [b, m, this.latentDim]))
    }
    const out = this.decoder.apply(params['decoder'] as Params, concat(parts, -1))
    const mu = sliceAxis(out, -1, 0, this.yDim)
    const std = add(mul(softplus(sliceAxis(out, -1, this.yDim, 2 * this.yDim)), 1 - this.minStd), this.minStd)
    return batched ? { mean: mu, std } : { mean: reshape(mu, [m, this.yDim]), std: reshape(std, [m, this.yDim]) }
  }
}

const promote2 = (v: Value): Value => (v.shape.length === 1 ? reshape(v, [1, ...v.shape]) : v)

/**
 * A neural process. The conditional neural process (the default) averages the encoded context pairs; `aggregate:
 * 'attention'` lets each target input attend to them (the attentive neural process); `latent` adds a Gaussian latent
 * variable, so that draws at several targets share one function. Train it with {@link neuralProcessLoss} over functions
 * drawn from a distribution of tasks.
 *
 * @param options - The widths, the aggregator, the latent width and the key.
 * @returns The model: `params`, `apply`, `latentDistribution`.
 * @throws OmaiError with code `value` for non-positive dimensions.
 * @concept meta-learning
 * @index structure Neural process: encoder, mean or attention aggregation, optional latent, Gaussian decoder.
 * @example
 * ```ts
 * import { neuralProcess } from 'omai-engine/nn'
 * const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 8 })
 * model.apply(model.params, { x: [[0], [1]], y: [[0], [1]] }, [[0.5], [2]]).mean.shape // => [2, 1]
 * ```
 */
export function neuralProcess(options: NeuralProcessOptions): NeuralProcess {
  return new NeuralProcess(options)
}

/**
 * The KL divergence of two diagonal Gaussians over the latent variable, summed over its dimensions: the term of the
 * latent neural process's bound that pulls the context's Gaussian towards the one given all the points.
 *
 * @param posterior - The Gaussian given all the points.
 * @param prior - The Gaussian given the context.
 * @returns `KL(posterior || prior)` per task, `[b]` (a scalar for one task).
 * @concept meta-learning
 * @index function KL divergence between two diagonal Gaussian latents.
 * @example
 * ```ts
 * import { latentKl } from 'omai-engine/nn'
 * import { item, tensor } from 'omai-engine/tensor'
 * item(latentKl({ mean: tensor([1]), std: tensor([1]) }, { mean: tensor([0]), std: tensor([1]) })) // => 0.5
 * ```
 */
export function latentKl(posterior: LatentDistribution, prior: LatentDistribution): Value {
  return sum(klDivergence(normalDist(posterior.mean, posterior.std), normalDist(prior.mean, prior.std)), -1)
}
