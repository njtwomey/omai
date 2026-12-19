/**
 * A hypernetwork (Ha, Dai and Le, 2017): a small network that writes the weights of another. `HyperNetwork` takes the
 * network whose weights it writes (the target) and the length of a condition vector; `weights` gives the target's
 * parameters for one condition, `applyTarget` runs the target with them, and the module itself does both.
 */

import { vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  asTensor,
  concat,
  isValue,
  mul,
  reshape,
  sizeOf,
  sliceAxis,
  type TensorLike,
  type TreeDef,
  treeFlatten,
  treeLeaves,
  treeUnflatten,
  type Value,
} from '../../tensor/index.ts'
import { ReLU, Tanh } from '../module/activations.ts'
import { Composite, Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { type ApplyContext, childScope, initKey, type Module, type Params, tap } from '../module/module.ts'

/** Options of {@link HyperNetwork}. */
export interface HyperNetworkOptions {
  /** The length of the condition vector. */
  readonly conditionSize: number
  /** Hidden widths of the generator (default `[32]`). */
  readonly hidden?: readonly number[]
  /** The generator's activation (default `relu`). */
  readonly activation?: 'relu' | 'tanh'
  /** How far the generated weights start from a fresh target's, as a factor on the output layer (default 0.1). */
  readonly spread?: number
  /** The key of the initial weights (default 0). */
  readonly key?: Key
}

/**
 * A network whose weights are written by another. The generator maps a condition `z` to one vector holding every
 * parameter of the target (in the order of its sorted parameter paths), and its last layer starts with a fresh target's
 * weights as its bias, so training begins from an ordinary initialisation that the condition barely moves.
 *
 * Applied to `[x, z]`: with one condition `z` of shape `[conditionSize]` the target runs on `x` with the weights of
 * `z`; with conditions `[tasks, conditionSize]`, `x` is `[tasks, rows, ...]` and every task has weights of its own.
 * The generated weights are tapped as `weights` and the target's layers under `target`.
 *
 * @concept architectures
 * @index module A network that writes the weights of another from a condition.
 * @example
 * ```ts
 * import { blocks, mlp } from 'omai-engine/nn'
 * const net = new blocks.HyperNetwork(mlp([1, 4, 1]), { conditionSize: 2 })
 * const weights = net.weights([1, 0])
 * Object.keys(weights) // => ['0', '2']
 * net.applyTarget([[0.5]], weights).shape // => [1, 1]
 * net.generated // => 13
 * ```
 */
export class HyperNetwork extends Composite<readonly [Value, Value], Value> {
  readonly kind = 'HyperNetwork'
  /** The network whose weights are written. Its own weights are not used. */
  readonly target: Module
  readonly conditionSize: number
  readonly hidden: readonly number[]
  readonly spread: number
  /** How many numbers the generator writes: the target's parameter count. */
  readonly generated: number
  private readonly def: TreeDef
  private readonly shapes: readonly (readonly number[])[]

  constructor(target: Module, options: HyperNetworkOptions) {
    const { conditionSize, hidden = [32], activation = 'relu', spread = 0.1 } = options
    if (treeLeaves(target.initBuffers()).length > 0)
      throw new OmaiError('value', 'HyperNetwork: a target with running statistics (batch norm) cannot be generated')
    const flat = treeFlatten(target.params)
    const shapes = flat.leaves.map((leaf) => leaf.shape)
    const generated = shapes.reduce((a, s) => a + sizeOf(s), 0)
    if (generated === 0) throw new OmaiError('value', 'HyperNetwork: the target has no parameters')
    const k = initKey('HyperNetwork', options.key)
    const layers: Module[] = []
    let from = conditionSize
    for (const [i, width] of hidden.entries()) {
      layers.push(new Linear(from, width, { key: foldIn(k, i) }), activation === 'relu' ? new ReLU() : new Tanh())
      from = width
    }
    layers.push(new Linear(from, generated, { key: foldIn(k, hidden.length) }))
    super({ generator: new Sequential(...layers) })
    this.target = target
    this.conditionSize = conditionSize
    this.hidden = hidden
    this.spread = spread
    this.generated = generated
    this.def = flat.def
    this.shapes = shapes
    this.setParams(this.initParams(k))
  }

  override extraRepr(): string {
    return `condition_size=${this.conditionSize}, generated=${this.generated}`
  }

  override initParams(k: Key): Params {
    const generator = this.part('generator').initParams(foldIn(k, 0))
    const last = String(2 * this.hidden.length)
    const out = generator[last] as { readonly weight: Value; readonly bias: Value }
    const start = treeFlatten(this.target.initParams(foldIn(k, 1))).leaves.map((leaf) =>
      reshape(leaf, [sizeOf(leaf.shape)]),
    )
    return { generator: { ...generator, [last]: { weight: mul(out.weight, this.spread), bias: concat(start, 0) } } }
  }

  protected override ownTaps(): readonly string[] {
    return ['weights']
  }

  override tapNames(): readonly string[] {
    return [...super.tapNames(), ...this.target.tapNames().map((name) => `target.${name}`)]
  }

  // One generated vector back into the target's parameter tree.
  private unflatten(vector: Value): Params {
    let offset = 0
    const leaves = this.shapes.map((shape) => {
      const size = sizeOf(shape)
      const leaf = reshape(sliceAxis(vector, 0, offset, offset + size), shape)
      offset += size
      return leaf
    })
    return treeUnflatten(this.def, leaves) as Params
  }

  private condition(z: Value): void {
    if (z.shape.length < 1 || z.shape.length > 2 || z.shape.at(-1) !== this.conditionSize)
      throw new OmaiError(
        'shape',
        `HyperNetwork: give a condition of ${this.conditionSize} numbers, or rows of them, not [${z.shape}]`,
      )
  }

  /**
   * The target's parameters for one condition.
   *
   * @param z - The condition, `[conditionSize]`.
   * @param params - The hypernetwork's parameters (default its own).
   * @returns A parameter tree of the target, for `applyTarget`.
   */
  weights(z: TensorLike | Value, params: Params = this.params): Params {
    const condition = isValue(z) ? z : asTensor(z as TensorLike)
    this.condition(condition)
    if (condition.shape.length !== 1)
      throw new OmaiError('shape', 'HyperNetwork: weights takes one condition; use apply for rows of conditions')
    const rows = this.part<Sequential>('generator').apply(
      params['generator'] as Params,
      reshape(condition, [1, this.conditionSize]),
    )
    return this.unflatten(reshape(rows, [this.generated]))
  }

  /**
   * The target run with given weights.
   *
   * @param x - The target's input.
   * @param weights - Parameters of the target, from `weights`.
   * @param ctx - The apply context (taps, training mode, key).
   * @returns The target's output.
   */
  applyTarget(x: TensorLike | Value, weights: Params, ctx: ApplyContext = {}): Value {
    return this.target.apply(weights, isValue(x) ? x : asTensor(x as TensorLike), ctx)
  }

  /** The output for `[x, z]`. */
  override apply(params: Params, input: readonly [Value, Value], ctx: ApplyContext = {}): Value {
    const [x, z] = input
    this.condition(z)
    const single = z.shape.length === 1
    const p = this.parts(params, ctx)
    const flat = p.run<Value, Value>('generator', single ? reshape(z, [1, this.conditionSize]) : z)
    p.done()
    tap(ctx, 'weights', flat)
    const scope = childScope(ctx, {}).child('target', 1)
    if (single) return this.applyTarget(x, this.unflatten(reshape(flat, [this.generated])), scope)
    if (x.shape.length < 2 || x.shape[0] !== z.shape[0])
      throw new OmaiError('shape', `HyperNetwork: with ${z.shape[0]} conditions, x is [${z.shape[0]}, rows, ...]`)
    const each = vmap((vector: Value, rows: Value) => this.target.apply(this.unflatten(vector), rows, scope))
    return each(flat, x) as Value
  }

  override forward(x: readonly [TensorLike, TensorLike], ctx: ApplyContext = {}): Value {
    return super.forward(x as never, ctx)
  }

  protected override prepare(input: unknown): readonly [Value, Value] {
    const [x, z] = input as readonly [TensorLike, TensorLike]
    return [isValue(x) ? x : asTensor(x), isValue(z) ? z : asTensor(z)]
  }

  outputShape(s: readonly number[]): number[] {
    return this.target.outputShape(s)
  }
}
