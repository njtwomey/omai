/**
 * The layer that applies adaptive computation time to depth: a block is applied step after step to every position, a
 * halting unit reads each new state, and a position stops when its halting probabilities have summed to 1 - epsilon (or
 * at the step limit); the output is the average of the states with the weights the halting gave, and the number of steps
 * (the ponder cost) is a loss the model can be charged for. Halted positions keep their state, so the others go on without
 * them changing, as in the Universal Transformer.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  add,
  asTensor,
  cast,
  expandDims,
  full,
  isValue,
  less,
  mean,
  mul,
  primalOf,
  sigmoid,
  sliceAxis,
  squeeze,
  stack,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { adaptiveHalting } from '../adaptive-halting.ts'
import { Composite } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { type ApplyContext, initKey, type Module, type Params } from '../module/module.ts'
import { timestepEmbedding } from './generative.ts'

/** Options of {@link AdaptiveDepth}. */
export interface AdaptiveDepthOptions {
  /** The width of the state (the last axis of the input). */
  readonly dim: number
  /** The most times the block is applied. */
  readonly maxSteps: number
  /** Halting tolerance (default 0.01). */
  readonly epsilon?: number
  /** The weight of the mean ponder cost in `loss` (default 0.01). */
  readonly timePenalty?: number
  /** Add the sinusoidal embedding of the step to the state before each application (default true). */
  readonly timestepEmbedding?: boolean
  /** The initial bias of the halting unit (default 1, as Graves: halting probabilities start near 0.73). */
  readonly haltBias?: number
  readonly key?: Key
}

/** What an {@link AdaptiveDepth} layer returns. */
export interface AdaptiveDepthOutput {
  /** The halting-weighted average of the states, same shape as the input. */
  readonly output: Value
  /** The steps each position took. */
  readonly steps: Value
  /** The remainder at each position's last step. */
  readonly remainders: Value
  /** The weight of every step `[..., steps run]`. */
  readonly weights: Value
  /** The ponder cost of each position, steps plus remainder. */
  readonly ponder: Value
  /** The auxiliary loss: `timePenalty` times the mean ponder cost. */
  readonly loss: Value
}

/**
 * Adaptive depth (the halting mechanism of the Universal Transformer and of ACT): applies a block to the state up to
 * `maxSteps` times. After each application a halting unit `sigmoid(w . state + b)` gives every position a halting
 * probability; a position stops when they sum to 1 - epsilon (the last step takes the remainder, see
 * {@link adaptiveHalting}) and its state is then held, while the others go on. The output is the average of the states
 * with the halting weights, so the layer is differentiable in everything, and `loss` is the ponder cost for the training
 * objective. The block can be any module from states to states, or to a record with an `output` (a transformer block);
 * its parameters are the same at every step. The run ends early when every position has halted.
 *
 * @concept adaptive-computation
 * @index module Adaptive depth: apply a block until a halting unit stops each position, with ponder cost.
 * @example
 * ```ts
 * import { blocks, Lambda } from 'omai-engine/nn'
 * import { add } from 'omai-engine/tensor'
 * const layer = new blocks.AdaptiveDepth(new Lambda((x) => add(x, 1)), { dim: 2, maxSteps: 4, timestepEmbedding: false })
 * layer.forward([[0, 0]]).output.shape // => [1, 2]
 * ```
 */
export class AdaptiveDepth extends Composite<Value, AdaptiveDepthOutput> {
  readonly kind = 'AdaptiveDepth'
  readonly dim: number
  readonly maxSteps: number
  readonly epsilon: number
  readonly timePenalty: number
  readonly stepEmbedding: boolean
  readonly haltBias: number

  constructor(block: Module<Value, Value | { readonly output: Value }>, options: AdaptiveDepthOptions) {
    const { dim, maxSteps } = options
    if (!Number.isInteger(dim) || dim < 1 || !Number.isInteger(maxSteps) || maxSteps < 1)
      throw new OmaiError(
        'value',
        `AdaptiveDepth: dim and maxSteps must be positive integers, got ${dim} and ${maxSteps}`,
      )
    const k = initKey('AdaptiveDepth', options.key)
    super({ block, halt: new Linear(dim, 1, { key: foldIn(k, 0) }) })
    this.dim = dim
    this.maxSteps = maxSteps
    this.epsilon = options.epsilon ?? 0.01
    this.timePenalty = options.timePenalty ?? 0.01
    this.stepEmbedding = options.timestepEmbedding ?? true
    this.haltBias = options.haltBias ?? 1
    this.setParams(this.withHaltBias(this.params))
  }

  private withHaltBias(p: Params): Params {
    return { ...p, halt: { ...(p['halt'] as Params), bias: full([1], this.haltBias) } }
  }

  override initParams(key: Key): Params {
    return this.withHaltBias(super.initParams(key))
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): AdaptiveDepthOutput {
    const p = this.parts(params, ctx)
    const threshold = 1 - this.epsilon
    let state: Value = asTensor(x)
    const lead = state.shape.slice(0, -1)
    let cumulative: Value = full(lead, 0)
    const states: Value[] = []
    const probs: Value[] = []
    for (let t = 0; t < this.maxSteps; t++) {
      const running = less(cumulative, threshold)
      if (t > 0 && !toFlat(running).some((r) => r !== 0)) break
      const input = this.stepEmbedding ? add(state, timestepEmbedding([t], this.dim)) : state
      const result = p.run<Value, Value | { readonly output: Value }>('block', input)
      const next = isValue(result) ? result : (result as { readonly output: Value }).output
      const h = squeeze(sigmoid(p.run<Value, Value>('halt', next)), -1)
      // Halted positions keep their state; the others take the new one.
      state = where(expandDims(running, -1), next, state)
      states.push(state)
      probs.push(h)
      cumulative = add(cumulative, mul(cast(running, 'float64'), primalOf(h)))
    }
    p.done()
    const halting = adaptiveHalting(stack(probs, -1), { epsilon: this.epsilon })
    let output: Value = mul(sliceAxis(halting.weights, -1, 0, 1), states[0] as Value)
    for (let t = 1; t < states.length; t++)
      output = add(output, mul(sliceAxis(halting.weights, -1, t, t + 1), states[t] as Value))
    return { output, ...halting, loss: mul(mean(halting.ponder), this.timePenalty) }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, maxSteps=${this.maxSteps}, epsilon=${this.epsilon}`
  }
}
