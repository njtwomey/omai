/**
 * Layers by name: every module of a network with its path in the module tree (torch's `named_modules`), and what each
 * layer gives at an input, under the same names. A per-layer measure written over these works on any network, built here
 * or elsewhere, with no code for the layers one at a time.
 */

import { asTensor, type Tensor, type TensorLike, type Value } from '../tensor/index.ts'
import { tapContext } from '../trace/index.ts'
import type { Module, Params } from './module/module.ts'

/** A module with its path from the network it is part of (`layer1.0.conv1`). */
export type NamedModule = readonly [name: string, module: Module<never, unknown>]

/**
 * Every module of a network with its path, in the order of the tree: a container before its parts, parts in the order
 * they were added. The network itself is left out.
 *
 * @param module - The network.
 * @returns The names and modules.
 * @concept modules
 * @index function Every layer of a network with its path in the tree.
 * @example
 * ```ts
 * import { mlp, namedModules } from 'omai-engine/nn'
 * namedModules(mlp([2, 4, 1])).map(([name, m]) => `${name} ${m.kind}`) // => ['0 Linear', '1 ReLU', '2 Linear']
 * ```
 */
export function namedModules(module: Module<never, unknown>): NamedModule[] {
  const walk = (m: Module<never, unknown>, path: string): NamedModule[] =>
    m.children().flatMap(([name, child]) => {
      const at = path === '' ? name : `${path}.${name}`
      return [[at, child] as const, ...walk(child, at)]
    })
  return walk(module, '')
}

/** Options of {@link layerActivations}. */
export interface LayerActivationOptions {
  /** The parameters to run with (default the module's own). */
  readonly params?: Params
  /** The buffers to run with (default the module's own). */
  readonly buffers?: Params
}

/**
 * What every layer of a network gives at an input, by the layer's name, from one forward pass in evaluation mode: the
 * output of each layer that taps one (linear, convolution, activation and normalisation layers, and every part of a
 * `NamedSequential`) under its path, and any other tapped value under its tap name (attention weights under
 * `<layer>.weights`). The network's own output tap, if it has one, is `output`.
 *
 * @param module - The network.
 * @param x - An input batch.
 * @param options - `params` and `buffers`.
 * @returns The activations by name, in the order they were computed.
 * @concept probing
 * @index function What every layer of a network gives at an input, by name.
 * @example
 * ```ts
 * import { layerActivations, mlp } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = mlp([2, 4, 1], { key: key(0) })
 * Object.entries(layerActivations(net, [[1, 2]])).map(([name, a]) => `${name} ${a.shape.join('x')}`) // => ['0 1x4', '1 1x4', '2 1x1']
 * ```
 */
export function layerActivations(
  module: Module,
  x: TensorLike,
  options: LayerActivationOptions = {},
): Record<string, Tensor> {
  const taps = tapContext(true, { outputs: true })
  module.apply(options.params ?? module.params, asTensor(x) as Value, {
    train: false,
    buffers: options.buffers ?? module.buffers,
    taps,
  })
  return Object.fromEntries(
    [...taps.entries].map(([name, v]) => [name.replace(/\.output$/, ''), v.value as Tensor] as const),
  )
}
