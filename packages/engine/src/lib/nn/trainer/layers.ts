/**
 * The layers of a network as the trainer base reads them: every module of its tree that computes or holds parameters,
 * numbered in the order of the tree (`layer/0`, `layer/1`, ... on the tape), the part of a parameter tree at a layer, and
 * the outputs of the layers side by side, as a query reports them.
 */

import { concat, cumsum, reshape, type Tensor, tensor, type Value, zeros } from '../../tensor/index.ts'
import type { Module, Params } from '../module/module.ts'

/** A layer of a network: a module of its tree with no parts, or one with parameters of its own beside its parts. */
export interface Layer {
  readonly index: number
  /** Its path in the tree (`layers.0.norm`); `undefined` for a network that is itself the one layer. */
  readonly name: string | undefined
  readonly module: Module
  /** The parameters that are its own, when it also has parts. */
  readonly own?: readonly string[]
}

/**
 * The layers of a module, in the order of its tree: every module below it that computes or holds parameters. A flat
 * `Sequential` is numbered by its children. Any other network (a sequence model, a KAN, an additive net, a
 * `Sequential` with another inside it) is numbered by the parts of its whole tree, so `layer/0` is its first part.
 *
 * @param model - The network.
 * @returns Its layers, in order.
 * @example
 * ```ts
 * import { layersOf, Linear, ReLU, Sequential } from 'omai-engine/nn'
 * layersOf(new Sequential(new Linear(2, 3), new ReLU(), new Linear(3, 1))).map((l) => l.name) // => ['0', '1', '2']
 * ```
 */
export function layersOf(model: Module): readonly Layer[] {
  const out: Layer[] = []
  const visit = (module: Module, name: string | undefined): void => {
    const parts = module.children() as readonly (readonly [string, Module])[]
    const own = Object.keys(module.params).filter((k) => !parts.some(([n]) => n === k))
    if (parts.length === 0 || own.length > 0)
      out.push({ index: out.length, name, module, ...(parts.length === 0 ? {} : { own }) })
    for (const [n, part] of parts) visit(part, name === undefined ? n : `${name}.${n}`)
  }
  visit(model, undefined)
  return out
}

/**
 * The part of a parameter or buffer tree that is at a layer's path (the whole tree for a network that is one layer).
 *
 * @param tree - The parameters or buffers of the whole network.
 * @param l - The layer.
 * @returns The part of the tree at the layer.
 * @example
 * ```ts
 * import { layersOf, layerTree, Linear, Sequential } from 'omai-engine/nn'
 * const net = new Sequential(new Linear(2, 3), new Linear(3, 1))
 * Object.keys(layerTree(net.params, layersOf(net)[1] as never)).sort() // => ['bias', 'weight']
 * ```
 */
export function layerTree(tree: Params, l: Layer): Params {
  if (l.name === undefined) return tree
  let at: Params | undefined = tree
  for (const part of l.name.split('.')) at = at?.[part] as Params | undefined
  return at ?? {}
}

/**
 * The outputs of a network's layers side by side, `values` `[rows, units]`, and the column each layer starts at (the
 * last offset is the number of units): what a query reports of layers of different widths.
 *
 * @param outputs - The output of each layer, one row per query.
 * @param rows - The number of queries.
 * @returns The outputs side by side and the offsets of the layers.
 * @example
 * ```ts
 * import { sideBySideLayers } from 'omai-engine/nn'
 * import { toFlat, zeros } from 'omai-engine/tensor'
 * const side = sideBySideLayers([zeros([2, 3]), zeros([2, 1])], 2)
 * side.values.shape // => [2, 4]
 * toFlat(side.offsets) // => [0, 3, 4]
 * ```
 */
export function sideBySideLayers(
  outputs: readonly Value[],
  rows: number,
): { readonly values: Tensor<'float64'>; readonly offsets: Tensor<'int32'> } {
  const flat = outputs.map((o) => reshape(o, [rows, -1]) as Tensor)
  // The widths are those of the flattened layers: a layer of edges `[rows, in, out]` takes `in * out` columns.
  const widths = tensor([0, ...flat.map((o) => o.shape[1] ?? 0)], { dtype: 'int32' })
  return {
    values: (flat.length === 0 ? zeros([rows, 0]) : concat(flat, 1)) as Tensor<'float64'>,
    offsets: cumsum(widths) as Tensor<'int32'>,
  }
}
