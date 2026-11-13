/**
 * Networks of variational layers: `bayesianMlp` builds a multilayer perceptron of `BayesLinear` layers, `networkKl` sums
 * the closed-form KL of every variational layer of a module tree, and `GaussianNoiseHead` is a last layer that adds a
 * learned observation noise to a regression network (a log standard deviation per output, appended to the output as extra
 * columns, so the Gaussian likelihood of `elbo.ts` can read it).
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { add, asTensor, concat, full, type Value, zeros } from '../../tensor/index.ts'
import { ReLU } from '../module/activations.ts'
import { Sequential } from '../module/containers.ts'
import { type ApplyContext, Module, type Params } from '../module/module.ts'
import { BayesLinear, type BayesLinearOptions } from './bayes-linear.ts'

/** A module with a KL divergence from its posterior to its prior (the `BayesLinear` layers). */
export interface VariationalModule {
  /** The closed-form `KL(q || prior)` of the module's own variational parameters. */
  kl(params: Params): Value
}

const isVariational = (m: unknown): m is VariationalModule => typeof (m as Partial<VariationalModule>).kl === 'function'

/**
 * The KL divergence from the posterior to the prior of a whole network: the sum of `kl` over every variational layer in
 * the module tree (layers without a posterior contribute nothing).
 *
 * @param model - The module.
 * @param params - Its parameters (default the module's own).
 * @returns A scalar in nats, differentiable in the parameters.
 * @concept bayesian-neural-networks
 * @index function Closed-form KL(q || prior) summed over the variational layers of a network.
 * @example
 * ```ts
 * import { bayesianMlp, networkKl } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * item(networkKl(bayesianMlp([1, 2, 1], { key: key(0) }))) > 0 // => true
 * ```
 */
export function networkKl(model: Module<never, unknown>, params: Params = model.params): Value {
  let total: Value = asTensor(0)
  if (isVariational(model)) total = add(total, model.kl(params))
  for (const [name, child] of model.children()) {
    const p = params[name]
    if (p !== undefined) total = add(total, networkKl(child, p as Params))
  }
  return total
}

/** Options of {@link bayesianMlp}. */
export interface BayesianMlpOptions extends Omit<BayesLinearOptions, 'key'> {
  /** The hidden activation (default ReLU). */
  readonly activation?: () => Module
  /** The key of the initialisation; layer `i` takes `foldIn(key, i)`. */
  readonly key?: Key
}

/**
 * A multilayer perceptron of {@link BayesLinear} layers with an activation between them: every layer has a mean-field
 * Gaussian posterior and the same prior, initial scale and forward estimator.
 *
 * @param widths - Layer widths from input to output (at least two).
 * @param options - The activation, the key and the options of every layer (`priorScale`, `initialScale`, `estimator`...).
 * @returns The network, a `Sequential`.
 * @concept bayesian-neural-networks
 * @index function Multilayer perceptron of Bayesian linear layers (mean-field Gaussian weights).
 * @example
 * ```ts
 * import { bayesianMlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * bayesianMlp([1, 3, 1], { key: key(0) }).parameterCount() // => 20
 * ```
 */
export function bayesianMlp(widths: readonly number[], options: BayesianMlpOptions = {}): Sequential {
  if (widths.length < 2) throw new OmaiError('value', 'bayesianMlp: need at least an input and an output width')
  const { activation, key, ...layer } = options
  const layers: Module[] = []
  for (let i = 0; i + 1 < widths.length; i++) {
    layers.push(
      new BayesLinear(widths[i] ?? 0, widths[i + 1] ?? 0, {
        ...layer,
        ...(key === undefined ? {} : { key: foldIn(key, i) }),
      }),
    )
    if (i + 2 < widths.length) layers.push(activation === undefined ? new ReLU() : activation())
  }
  return new Sequential(...layers)
}

/** Options of {@link GaussianNoiseHead}. */
export interface GaussianNoiseHeadOptions {
  /** The initial observation standard deviation (default 0.5). */
  readonly initialNoise?: number
}

/**
 * A last layer for regression with a learned observation noise: the output `[..., o]` of the layers before it is passed
 * on with `o` more columns holding the log standard deviation of the noise, one learned parameter per output, the same for
 * every row (`[..., 2 o]`: means, then log standard deviations). The Gaussian likelihood of `elbo.ts` with no fixed
 * noise reads those columns. The noise is a point estimate (a parameter with no prior).
 *
 * @concept bayesian-neural-networks
 * @example
 * ```ts
 * import { GaussianNoiseHead } from 'omai-engine/nn'
 * new GaussianNoiseHead(1, { initialNoise: 0.1 }).forward([[2], [3]]).shape // => [2, 2]
 * ```
 */
export class GaussianNoiseHead extends Module {
  readonly kind = 'GaussianNoiseHead'
  readonly outputs: number
  readonly initialNoise: number

  constructor(outputs: number, options: GaussianNoiseHeadOptions = {}) {
    super()
    this.outputs = outputs
    this.initialNoise = options.initialNoise ?? 0.5
    if (!(this.initialNoise > 0))
      throw new OmaiError('value', `GaussianNoiseHead: initialNoise must be positive, got ${this.initialNoise}`)
    this.params = this.initParams()
  }

  override initParams(_key?: Key): Params {
    return { log_sigma: full([this.outputs], Math.log(this.initialNoise)) }
  }

  apply(params: Params, x: Value, _ctx: ApplyContext = {}): Value {
    if (x.shape[x.shape.length - 1] !== this.outputs)
      throw new OmaiError('shape', `GaussianNoiseHead: expected ${this.outputs} features, got [${x.shape.join(', ')}]`)
    return concat([x, add(zeros(x.shape), params['log_sigma'] as Value)] as Value[], -1)
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -1), 2 * this.outputs]
  }

  override extraRepr(): string {
    return `outputs=${this.outputs}`
  }
}
