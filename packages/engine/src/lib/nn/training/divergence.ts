/**
 * Where training went non-finite: `locateNonFinite` checks one forward and backward pass and names the first input,
 * parameter, layer output, loss or gradient that holds a NaN or an infinity, and `divergenceLocator` is the same check
 * as a callback of `fit`, which names the step too. Layers are seen through their taps (`<path>.output`), in the order
 * they run.
 */

import type { TabularData } from '../../data/index.ts'
import type { Key } from '../../random/index.ts'
import {
  asTensor,
  isfinite,
  isnan,
  item,
  logicalNot,
  sum,
  type TensorLike,
  treePaths,
  type Value,
} from '../../tensor/index.ts'
import { tapContext } from '../../trace/index.ts'
import type { Module, Params } from '../module/module.ts'
import type { Callback } from './callbacks.ts'
import { lossAndGrads } from './state.ts'

/**
 * A place that holds values that are not numbers. `where` says what kind of place: the `input` (or the targets), a
 * `parameter`, an activation a layer tapped (`layer`), the `loss`, a parameter's `gradient` or its `update`. `name` is
 * the parameter's path or the tap's name (`x` or `y` for the input, `loss` for the loss).
 */
export interface NonFiniteSite {
  readonly where: 'input' | 'parameter' | 'layer' | 'loss' | 'gradient' | 'update'
  readonly name: string
  /** How many of its values are NaN, and how many infinite. */
  readonly nan: number
  readonly infinite: number
}

type Named = readonly (readonly [string, Value])[]

const count = (where: NonFiniteSite['where'], name: string, value: Value): NonFiniteSite | undefined => {
  const bad = item(sum(logicalNot(isfinite(value))))
  if (bad === 0) return undefined
  const nan = item(sum(isnan(value)))
  return { where, name, nan, infinite: bad - nan }
}

const firstOf = (where: NonFiniteSite['where'], values: Named): NonFiniteSite | undefined => {
  for (const [name, value] of values) {
    const site = count(where, name, value)
    if (site !== undefined) return site
  }
  return undefined
}

/**
 * The parameters (or their gradients) in the order their layers run, as the taps of the forward pass show it: a
 * parameter belongs to the nearest module above it that tapped something. Parameters of untapped modules keep the
 * order of their paths and come last.
 */
function inRunOrder(tree: Params, taps: readonly string[]): Named {
  const rank = (path: string): number => {
    const parts = path.split('.').slice(0, -1)
    for (;;) {
      const prefix = parts.length === 0 ? '' : `${parts.join('.')}.`
      // The module's own output is its last word; without one, the last thing it tapped.
      const own = taps.indexOf(`${prefix}output`)
      if (own >= 0) return own
      if (parts.length === 0) return taps.length
      const last = taps.findLastIndex((t) => t.startsWith(prefix))
      if (last >= 0) return last
      parts.pop()
    }
  }
  return Object.entries(treePaths(tree))
    .map(([path, value]) => [path, value as Value, rank(path)] as const)
    .sort((a, b) => a[2] - b[2])
    .map(([path, value]) => [path, value] as const)
}

/** What one step measured, in the order the values came to be. */
interface Step {
  readonly params: Params
  readonly activations: Named
  readonly loss: number
  readonly grads: Params
}

/** The first non-finite value of a step: parameters, then layers as they ran, the loss, and the gradients backwards. */
function firstInStep(step: Step): NonFiniteSite | undefined {
  const taps = step.activations.map(([name]) => name)
  return (
    firstOf('parameter', inRunOrder(step.params, taps)) ??
    firstOf('layer', step.activations) ??
    firstOf('loss', [['loss', asTensor(step.loss)]]) ??
    firstOf('gradient', inRunOrder(step.grads, taps).toReversed())
  )
}

/** The tensors of an input that may be a record of them (a graph's features and edges). */
function inputs(name: string, x: unknown): Named {
  if (typeof x === 'object' && x !== null && !Array.isArray(x) && !('shape' in x))
    return Object.entries(x).flatMap(([key, value]) => inputs(`${name}.${key}`, value))
  return x === undefined ? [] : [[name, asTensor(x as TensorLike)]]
}

/**
 * The first thing that is not finite in one forward and backward pass of a module at some parameters: the input, then
 * the parameters, the layers in the order they run, the loss, and the gradients in the order the backward pass reaches
 * them. Nothing is changed. For a run that ended `diverged`, give the parameters and the batch of the step before (or
 * run `fit` again with {@link divergenceLocator}, which the run's keys make the same run).
 *
 * @param model - The module.
 * @param x - The input of the pass.
 * @param loss - The objective of the output.
 * @param options - `params` and `buffers` (default the module's own), the dropout `key` and `train` (default true).
 * @returns The place, or undefined when everything is finite.
 * @concept training
 * @index function Name the first layer, parameter or gradient that is not finite.
 * @example
 * ```ts
 * import { Linear, locateNonFinite, ReLU, Sequential } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { sum, tensor } from 'omai-engine/tensor'
 * const net = new Sequential(new Linear(2, 3, { key: key(0) }), new ReLU(), new Linear(3, 1, { key: key(1) }))
 * // Finite weights in the last layer, large enough that its sum is not.
 * const params = { ...net.params, '2': { weight: tensor([[1e308, 1e308, 1e308]]), bias: tensor([1e308]) } }
 * locateNonFinite(net, [[100, 100]], (y) => sum(y), { params })?.name // => '2.output'
 * ```
 */
export function locateNonFinite<I>(
  model: Module<I, Value>,
  x: I,
  loss: (output: Value) => Value,
  options: { readonly params?: Params; readonly buffers?: Params; readonly key?: Key; readonly train?: boolean } = {},
): NonFiniteSite | undefined {
  const bad = firstOf('input', inputs('x', x))
  if (bad !== undefined) return bad
  const params = options.params ?? model.params
  const taps = tapContext(true, { outputs: true })
  const r = lossAndGrads(model, params, options.buffers ?? model.buffers, x, loss, {
    taps,
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.train === undefined ? {} : { train: options.train }),
  })
  const activations = [...taps.entries].map(([name, v]) => [name, v.value] as const)
  return firstInStep({ params, activations, loss: r.loss, grads: r.grads })
}

/** A {@link NonFiniteSite} found by {@link divergenceLocator}, with the step it was found at. */
export interface Divergence extends NonFiniteSite {
  /** The step of `fit` (minibatches taken, as the tape labels it). */
  readonly step: number
}

/** The callback {@link divergenceLocator} returns: `found` is filled in during the run. */
export interface DivergenceLocator extends Callback {
  /** The first place that was not finite, once a step has broken; undefined while all is well. */
  readonly found: Divergence | undefined
}

/**
 * A callback of `fit` that names where a run stopped being finite. At the first step whose loss, gradient or new
 * parameters hold a NaN or an infinity it looks through that step in order (parameters, layers as they ran, loss,
 * gradients backwards, updates) and keeps the first place in `found`, with a line on the run's log. It only watches:
 * the run goes on and ends as it would have. It asks the loop to tap every layer, and it sees gradient phases only
 * (not L-BFGS).
 *
 * @param options - `data`, the training data, to have its rows checked first: a NaN among them is otherwise named as
 *   the first layer that reads it.
 * @returns The callback; give it to `fit`'s `callbacks` and read `found` afterwards.
 * @concept training-callbacks
 * @index function Callback that names where training went NaN or infinite.
 * @example
 * ```ts
 * import { xy } from 'omai-engine/data'
 * import { mse } from 'omai-engine/losses'
 * import { divergenceLocator, fit, Linear } from 'omai-engine/nn'
 * import { sgd } from 'omai-engine/optim'
 * import { key } from 'omai-engine/random'
 * const locator = divergenceLocator()
 * const data = xy([[1], [2], [3]], [[2], [4], [6]])
 * const optimizer = sgd({ learningRate: 10 })
 * fit(new Linear(1, 1, { key: key(0) }), data, { loss: mse, optimizer, epochs: 500, callbacks: [locator] }).status // => 'diverged'
 * locator.found?.where // => 'loss'
 * ```
 */
export function divergenceLocator(options: { readonly data?: TabularData } = {}): DivergenceLocator {
  let found: Divergence | undefined
  let before: { readonly params: Params; readonly grads: Params } | undefined
  let updates: Params | undefined
  return {
    name: 'divergenceLocator',
    tapsActivations: true,
    get found() {
      return found
    },
    onTrainStart: () => {
      found = undefined
    },
    onAfterBackward: (ctx) => {
      before = { params: ctx.params, grads: ctx.grads }
      updates = undefined
    },
    onBeforeOptimizerStep: (ctx) => {
      updates = ctx.updates
    },
    onBatchEnd: (ctx) => {
      if (found !== undefined || before === undefined) return
      const activations = [...ctx.activations]
      const taps = activations.map(([name]) => name)
      const broken =
        !Number.isFinite(ctx.loss) ||
        firstOf('gradient', inRunOrder(before.grads, taps)) !== undefined ||
        firstOf('parameter', inRunOrder(ctx.params, taps)) !== undefined
      if (!broken) return
      const rows = options.data
      const site =
        (rows === undefined ? undefined : firstOf('input', [...inputs('x', rows.x), ...inputs('y', rows.y)])) ??
        firstInStep({ params: before.params, activations, loss: ctx.loss, grads: before.grads }) ??
        (updates === undefined ? undefined : firstOf('update', inRunOrder(updates, taps))) ??
        firstOf('parameter', inRunOrder(ctx.params, taps))
      if (site === undefined) return
      // `ctx.step` is the step the hooks of this batch are labelled with.
      found = { ...site, step: ctx.step }
      ctx.run.log(
        ctx.step,
        'warn',
        `not finite: ${site.where} ${site.name} (${site.nan} NaN, ${site.infinite} infinite) at step ${ctx.step}`,
      )
    },
  }
}
