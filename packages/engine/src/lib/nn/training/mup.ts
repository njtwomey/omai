/**
 * The maximal update parameterisation (muP, Yang et al. 2022) as numbers per parameter, and the coordinate check that
 * validates a parameterisation: `mupScales` gives every weight its initial standard deviation and learning-rate
 * multiplier at a given width relative to a base width, under the standard parameterisation or muP, and
 * `coordinateCheck` trains a model at several widths for a few steps and reports how far each named activation moves,
 * which stays of one order across widths under muP and grows with the width under the standard parameterisation.
 */

import { valueAndGrad } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { mse } from '../../losses/index.ts'
import {
  applyUpdates,
  chain,
  type GradientTransformation,
  type ParamTree,
  scaleByAdam,
  scaleByLearningRate,
  scaleByTree,
} from '../../optim/index.ts'
import {
  asTensor,
  item,
  type MapLeaves,
  mean,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  treeFlatten,
  treeUnflatten,
  type Value,
} from '../../tensor/index.ts'

/** The standard parameterisation (SP: variance 1 / fan-in, one learning rate) or the maximal update parameterisation. */
export type Parameterisation = 'sp' | 'mup'

/** Options of {@link mupScales}. */
export interface MupScalesOptions {
  /** The parameters at the base width, the width the learning rate was tuned at (only their shapes are read). */
  readonly baseShapes: ParamTree
  /** The optimiser the rates are for (default 'adam'). */
  readonly optimiser?: 'adam' | 'sgd'
  /** Standard parameterisation or muP (default 'mup'). */
  readonly parameterisation?: Parameterisation
}

/** What {@link mupScales} returns: one number per parameter, in the structure of the parameters. */
export interface MupScales<P> {
  /** The initial standard deviation of each parameter (0 for vectors, which are not drawn at random). */
  readonly std: MapLeaves<P, Value, number>
  /** The learning-rate multiplier of each parameter, relative to the base learning rate. */
  readonly lr: MapLeaves<P, Value, number>
}

const prod = (xs: readonly number[]): number => xs.reduce((a, b) => a * b, 1)

/** The scales of one parameter of shape `shape` whose base-width shape is `base`. */
function scalesOf(
  shape: readonly number[],
  base: readonly number[],
  optimiser: 'adam' | 'sgd',
  parameterisation: Parameterisation,
): { std: number; lr: number } {
  if (shape.length !== base.length)
    throw new OmaiError(
      'shape',
      `mupScales: a parameter of rank ${shape.length} has a base shape of rank ${base.length}`,
    )
  if (shape.length < 2) {
    // A bias or gain: not drawn at random; it grows with the width like the output side of an input weight.
    const grows = parameterisation === 'mup' && optimiser === 'sgd' && shape[0] !== base[0]
    return { std: 0, lr: grows ? (shape[0] ?? 1) / (base[0] ?? 1) : 1 }
  }
  const [out, baseOut] = [shape[0] ?? 1, base[0] ?? 1]
  const [fanIn, baseFanIn] = [prod(shape.slice(1)), prod(base.slice(1))]
  const spStd = Math.sqrt(1 / fanIn)
  if (parameterisation === 'sp') return { std: spStd, lr: 1 }
  const [outGrows, inGrows] = [out !== baseOut, fanIn !== baseFanIn]
  const ratio = baseFanIn / fanIn
  if (inGrows && outGrows) return { std: spStd, lr: optimiser === 'adam' ? ratio : 1 }
  if (inGrows) return { std: Math.sqrt(1 / baseFanIn) * ratio, lr: ratio }
  if (outGrows) return { std: spStd, lr: optimiser === 'adam' ? 1 : out / baseOut }
  return { std: spStd, lr: 1 }
}

/**
 * The initial standard deviation and the learning-rate multiplier of every parameter at the width of `params`, relative
 * to the base width of `baseShapes` (muP, Yang et al. 2022, tables 3 and 8, in the form that equals the standard
 * parameterisation at the base width, so a learning rate tuned there carries over). Weights are `[out, in]` (the shape
 * of `Linear`; a convolution kernel's trailing axes make up the fan-in) and each is classified by which of its sides
 * grow with the width: input weights (the output side), hidden weights (both) and output weights (the input side).
 *
 * - Standard parameterisation: std = 1 / sqrt(fan-in), learning rate 1.
 * - muP with Adam: input weights as standard, learning rate 1; hidden weights as standard with learning rate n0 / n;
 *   output weights with std = sqrt(1 / n0) n0 / n and learning rate n0 / n (fan-ins n and n0).
 * - muP with SGD: input weights learning rate n / n0 (fan-outs), hidden weights 1, output weights n0 / n.
 * - Vectors (biases, gains) have std 0 and learning rate 1 (n / n0 under SGD when they grow).
 *
 * @param params - The parameters at the width to scale for.
 * @param options - `baseShapes` (the same tree at the base width), the optimiser and the parameterisation.
 * @returns `std` and `lr`: numbers in the structure of `params`.
 * @throws OmaiError with code `shape` when the two trees differ in structure or in the rank of a parameter, and
 *   `value` for an unknown optimiser or parameterisation.
 * @concept maximal-update-parameterisation
 * @index function Per-parameter init std and learning-rate multipliers for SP or muP, relative to a base width.
 * @example
 * ```ts
 * import { mupScales } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * // A hidden matrix four times wider than at the base width gets a quarter of the Adam learning rate.
 * const scales = mupScales({ hidden: zeros([64, 64]) }, { baseShapes: { hidden: zeros([16, 16]) } })
 * [scales.lr.hidden, scales.std.hidden] // => [0.25, 0.125]
 * ```
 */
export function mupScales<P extends ParamTree>(params: P, options: MupScalesOptions): MupScales<P> {
  const optimiser = options.optimiser ?? 'adam'
  const parameterisation = options.parameterisation ?? 'mup'
  if (optimiser !== 'adam' && optimiser !== 'sgd')
    throw new OmaiError('value', `mupScales: optimiser must be 'adam' or 'sgd', got ${String(optimiser)}`)
  if (parameterisation !== 'sp' && parameterisation !== 'mup')
    throw new OmaiError('value', `mupScales: parameterisation must be 'sp' or 'mup', got ${String(parameterisation)}`)
  const now = treeFlatten(params)
  const base = treeFlatten(options.baseShapes)
  if (now.leaves.length !== base.leaves.length || JSON.stringify(now.def) !== JSON.stringify(base.def))
    throw new OmaiError('shape', 'mupScales: baseShapes must have the structure of params')
  const scales = now.leaves.map((leaf, i) =>
    scalesOf(leaf.shape, (base.leaves[i] as Value).shape, optimiser, parameterisation),
  )
  return {
    std: treeUnflatten(
      now.def,
      scales.map((s) => s.std),
    ) as MapLeaves<P, Value, number>,
    lr: treeUnflatten(
      now.def,
      scales.map((s) => s.lr),
    ) as MapLeaves<P, Value, number>,
  }
}

/** The named activations of a forward pass: `output` is the prediction, the others are layers whose change is tracked. */
export type CoordinateCheckActivations = { readonly output: Value } & Readonly<Record<string, Value>>

/** A model at one width, as {@link coordinateCheck} builds it. */
export interface CoordinateCheckModel<P extends ParamTree = ParamTree> {
  /** The initial parameters at this width. */
  readonly params: P
  /** The named activations of a batch (their change is what is reported); `output` is what the loss reads. */
  readonly forward: (params: P, x: Value) => CoordinateCheckActivations
  /** Learning-rate multipliers per parameter (`mupScales(...).lr`; default all 1). */
  readonly lr?: ParamTree
}

/** Options of {@link coordinateCheck}. */
export interface CoordinateCheckOptions {
  /** Optimiser steps on the fixed batch. */
  readonly steps: number
  /** The optimiser (default 'adam'). */
  readonly optimiser?: 'adam' | 'sgd'
  /** The base learning rate. */
  readonly learningRate: number
  /** The batch every model trains on and is measured on. */
  readonly data: { readonly x: TensorLike; readonly y: TensorLike }
  /** The loss of the named activations and the targets (default the mean squared error of `output`). */
  readonly loss?: (activations: CoordinateCheckActivations, y: Value) => Value
}

/** The change of each named activation at each width: `output` and whatever else the forward pass names. */
export type CoordinateCheckChanges = { readonly output: number[] } & Readonly<Record<string, number[]>>

const rootMeanSquare = (v: Value): number => item(sqrt(mean(square(v))))

/**
 * The coordinate check (Yang et al. 2022): build the model at each width, train it for a few steps on one batch with the
 * learning-rate multipliers it carries, and measure the root-mean-square change of each named activation over the batch.
 * Under muP these changes stay of one order as the width grows, whatever the width; under the standard parameterisation
 * the hidden and output ones grow (or shrink) with it, so a plot against the width tells the two apart in a few steps.
 *
 * @param build - Makes the model at a width: parameters initialised (with `mupScales(...).std`), the forward pass that
 *   names its activations, and the multipliers.
 * @param widths - The widths to check.
 * @param options - Steps, optimiser, base learning rate, the batch and the loss.
 * @returns For each activation name, the change at each width, in the order of `widths`.
 * @throws OmaiError with code `value` for no widths, a negative or fractional number of steps or an unknown optimiser.
 * @concept maximal-update-parameterisation
 * @index function Coordinate check: how far each activation moves in a few steps, per width, for SP or muP.
 * @example
 * ```ts
 * import { coordinateCheck } from 'omai-engine/nn'
 * import { tensor, matmul, transpose, type Value } from 'omai-engine/tensor'
 * // A linear model of one weight per width: the output moves by the same amount whatever the width.
 * const build = (width: number) => ({
 *   params: { w: tensor([[1]]) },
 *   forward: (p: { w: Value }, x: Value) => ({ output: matmul(x, transpose(p.w)) }),
 * })
 * const data = { x: tensor([[1], [2]]), y: tensor([[0], [0]]) }
 * const changes = coordinateCheck(build, [4, 16], { steps: 1, learningRate: 0.1, data, optimiser: 'sgd' })
 * changes.output[0] === changes.output[1] // => true
 * ```
 */
export function coordinateCheck<P extends ParamTree>(
  build: (width: number) => CoordinateCheckModel<P>,
  widths: readonly number[],
  options: CoordinateCheckOptions,
): CoordinateCheckChanges {
  if (widths.length === 0) throw new OmaiError('value', 'coordinateCheck: need at least one width')
  if (!Number.isInteger(options.steps) || options.steps < 0)
    throw new OmaiError('value', `coordinateCheck: steps must be a non-negative integer, got ${options.steps}`)
  const optimiser = options.optimiser ?? 'adam'
  if (optimiser !== 'adam' && optimiser !== 'sgd')
    throw new OmaiError('value', `coordinateCheck: optimiser must be 'adam' or 'sgd', got ${String(optimiser)}`)
  const [x, y] = [asTensor(options.data.x) as Tensor, asTensor(options.data.y) as Tensor]
  const loss = options.loss ?? ((a: CoordinateCheckActivations, target: Value): Value => mse(a.output, target))
  const out: Record<string, number[]> = {}
  for (const width of widths) {
    const model = build(width)
    const links: GradientTransformation[] = []
    if (optimiser === 'adam') links.push(scaleByAdam())
    if (model.lr !== undefined) links.push(scaleByTree(model.lr))
    links.push(scaleByLearningRate(options.learningRate))
    const optimizer = chain(...links)
    let params: P = model.params
    let state = optimizer.init(params)
    const before = model.forward(params, x)
    const lossAndGrad = valueAndGrad((p: P) => loss(model.forward(p, x), y))
    for (let step = 0; step < options.steps; step++) {
      const { grad } = lossAndGrad(params)
      const update = optimizer.update(grad, state, params)
      state = update.state
      params = applyUpdates(params, update.updates) as P
    }
    const after = model.forward(params, x)
    for (const [name, value] of Object.entries(after)) {
      const series = out[name] ?? []
      series.push(rootMeanSquare(sub(value, before[name] as Value)))
      out[name] = series
    }
  }
  return out as CoordinateCheckChanges
}
