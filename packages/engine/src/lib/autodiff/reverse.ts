/**
 * The reverse-mode trace: a tape that records each primitive applied inside the trace, and `backward`, the sweep that
 * propagates output cotangents back to the leaves through each primitive's `vjp` rule. `grad`, `vjp` and `jacrev` build
 * on it.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  bind,
  isTraced,
  type MaybeZero,
  type Primitive,
  type Trace,
  type Traced,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { claimTrace } from './_level.ts'
import { expectSameAval } from './_validate.ts'

/** A recorded application of a primitive inside a reverse-mode trace. */
export interface TapeNode {
  readonly primitive: Primitive<unknown>
  readonly params: unknown
  readonly inputs: readonly ReverseValue[]
  readonly outputs: readonly Value[]
  /** The primals of the inputs, as the vjp rule reads them. */
  readonly primals: readonly Value[]
  /** Which inputs take a cotangent: the tracked ones (leaves and results of recorded nodes); rules may skip the others. */
  readonly needs: readonly boolean[]
  results: readonly ReverseValue[]
  /** The sort of the reverse sweep that last visited the node (0 before any): its visited mark. */
  mark: number
}

/**
 * A value inside a reverse-mode trace: its primal (a value of a lower level), and the node that produced it (`null`
 * for constants and leaves). Values record their own history; there is no global tape.
 */
export interface ReverseValue extends Traced {
  readonly primal: Value
  readonly node: TapeNode | null
  readonly leaf: boolean
  /** The value's index among the values of its trace, in the order they were made: where the sweep keeps its cotangent. */
  readonly slot: number
}

/**
 * A reverse-mode trace at one level.
 *
 * @concept reverse-mode-autodiff
 */
export interface ReverseTrace extends Trace {
  readonly kind: 'reverse'
  leafOf(primal: Value): ReverseValue
}

/**
 * Create a reverse-mode trace. Use {@link vjp} or `grad` rather than this directly.
 *
 * @param level - The trace's level.
 * @returns The trace.
 * @example
 * ```ts
 * import { reverseTrace } from 'omai-engine/autodiff'
 * reverseTrace(1).kind // => 'reverse'
 * ```
 */
export function reverseTrace(level: number): ReverseTrace {
  let made = 0
  const trace: ReverseTrace = {
    kind: 'reverse',
    level,
    lift: (x) => make(x, null, false),
    leafOf: (primal) => make(primal, null, true),
    process: <P>(primitive: Primitive<P>, inputs: readonly Traced[], params: P): readonly Value[] => {
      const rin = inputs as readonly ReverseValue[]
      const primals = rin.map((x) => x.primal)
      const outputs = bind(primitive, primals, params)
      const tracked = rin.some((x) => x.node !== null || x.leaf)
      if (!tracked || primitive.zeroDerivative === true) return outputs.map((o) => make(o, null, false))
      // Only tracked inputs (leaves and results of recorded nodes) take a cotangent; rules may skip the others.
      const needs = rin.map((x) => x.node !== null || x.leaf)
      const node: TapeNode = {
        primitive: primitive as Primitive<unknown>,
        params,
        inputs: rin,
        outputs,
        primals,
        needs,
        results: [],
        mark: 0,
      }
      node.results = outputs.map((o) => make(o, node, false))
      return node.results
    },
  }
  function make(primal: Value, node: TapeNode | null, leaf: boolean): ReverseValue {
    return { kind: 'traced', dtype: primal.dtype, shape: primal.shape, trace, primal, node, leaf, slot: made++ }
  }
  return claimTrace(trace)
}

// The marks handed out so far: each sort takes a new one, so a node's `mark` says whether this sort has visited it, with no
// set to build. A sort calls no rule and no other code, so two sorts never interleave.
let marks = 0

// The nodes the outputs depend on, every node after the nodes its inputs come from (a depth-first post-order, inputs
// pushed in order), and the number of cotangent slots the sweep needs: one past the last slot among the outputs and the
// results of those nodes (the values they depend on were made before them).
function topological(outputs: readonly ReverseValue[]): { readonly order: readonly TapeNode[]; readonly size: number } {
  const mark = ++marks
  const order: TapeNode[] = []
  let size = 0
  // A stack of nodes with, beside it, whether each entry is a node whose inputs were pushed (it is emitted when popped).
  const nodes: TapeNode[] = []
  const expanded: boolean[] = []
  for (const o of outputs) {
    if (o.slot >= size) size = o.slot + 1
    if (o.node !== null) {
      nodes.push(o.node)
      expanded.push(false)
    }
  }
  while (nodes.length > 0) {
    const node = nodes.pop() as TapeNode
    if (expanded.pop() === true) {
      order.push(node)
      continue
    }
    if (node.mark === mark) continue
    node.mark = mark
    const last = node.results[node.results.length - 1]
    if (last !== undefined && last.slot >= size) size = last.slot + 1
    nodes.push(node)
    expanded.push(true)
    for (const input of node.inputs) {
      const from = input.node
      if (from !== null && from.mark !== mark) {
        nodes.push(from)
        expanded.push(false)
      }
    }
  }
  return { order, size }
}

// The sweep over a sorted graph. Cotangents live in an array indexed by each value's slot. A value's cotangent is the sum
// of what its consumers send it, added in the order they come in the sweep.
function sweep(
  sorted: { readonly order: readonly TapeNode[]; readonly size: number },
  outputs: readonly ReverseValue[],
  cotangents: readonly MaybeZero[],
  leaves: readonly ReverseValue[],
): Value[] {
  const trace = outputs[0]?.trace
  for (const o of outputs) {
    if (o.trace !== trace) throw new OmaiError('value', 'backward: the outputs must be values of one reverse trace')
  }
  let size = sorted.size
  // A requested leaf that is the result of a node is kept when the node's results are released.
  let keep: Set<ReverseValue> | null = null
  for (const leaf of leaves) {
    if (leaf.trace !== trace) continue
    if (leaf.slot >= size) size = leaf.slot + 1
    if (leaf.node !== null) {
      keep ??= new Set()
      keep.add(leaf)
    }
  }
  const cts: (Value | undefined)[] = new Array(size)
  const accumulate = (slot: number, g: Value): void => {
    const prev = cts[slot]
    cts[slot] = prev === undefined ? g : add(prev, g)
  }
  for (let i = 0; i < outputs.length; i++) {
    const g = cotangents[i] ?? null
    if (g !== null) accumulate((outputs[i] as ReverseValue).slot, g)
  }
  const order = sorted.order
  for (let i = order.length - 1; i >= 0; i--) {
    const node = order[i] as TapeNode
    const results = node.results
    let reached = false
    const gs: MaybeZero[] = []
    for (const r of results) {
      const g = cts[r.slot]
      if (g === undefined) gs.push(null)
      else {
        gs.push(g)
        reached = true
      }
    }
    if (!reached) continue
    const rule = node.primitive.vjp
    if (rule === undefined) {
      throw new OmaiError('not-differentiable', `primitive ${node.primitive.name} has no derivative rule`, {
        primitive: node.primitive.name,
      })
    }
    const inputs = node.inputs
    const needs = node.needs
    const ins = rule(gs, node.primals, node.params, node.outputs, needs)
    for (let j = 0; j < inputs.length; j++) {
      const g = ins[j] ?? null
      if (g === null || needs[j] !== true) continue
      const x = inputs[j] as ReverseValue
      // A cotangent has the shape and dtype of its input; a rule that returns anything else is reported here, with the
      // primitive and the input, instead of being summed in by broadcasting.
      expectSameAval(g, x, `primitive ${node.primitive.name}: the vjp rule returned a cotangent for input ${j}`)
      accumulate(x.slot, g)
    }
    // The cotangents of this node's results are dead once its rule has run (every consumer comes earlier in the sweep),
    // so they are released here instead of being held until the sweep returns; a requested leaf is kept.
    for (const r of results) if (keep === null || !keep.has(r)) cts[r.slot] = undefined
  }
  return leaves.map(
    (leaf) => (leaf.trace === trace ? cts[leaf.slot] : undefined) ?? zeros(leaf.shape, { dtype: leaf.dtype }),
  )
}

/**
 * The reverse sweep: propagate output cotangents to the leaves.
 *
 * @param outputs - Values of one reverse trace.
 * @param cotangents - One cotangent per output (`null` for zero).
 * @param leaves - The leaves to return cotangents for.
 * @returns One cotangent per leaf (zeros when the outputs do not depend on it).
 * @throws OmaiError with code `not-differentiable` when a cotangent reaches a primitive without derivative rules.
 * @throws OmaiError with code `shape` or `dtype` when a primitive's vjp rule returns a cotangent whose shape or dtype
 *   is not that of its input (the error names the primitive and the input).
 * @throws OmaiError with code `value` when the outputs belong to more than one trace.
 * @concept reverse-mode-autodiff
 * @example
 * ```ts
 * import { reverseTrace, backward } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray } from 'omai-engine/tensor'
 * const t = reverseTrace(1)
 * const x = t.leafOf(tensor(3))
 * const y = mul(x, x)
 * toArray(backward([y as never], [tensor(1)], [x])[0]) // => 6
 * ```
 */
export function backward(
  outputs: readonly ReverseValue[],
  cotangents: readonly MaybeZero[],
  leaves: readonly ReverseValue[],
): Value[] {
  return sweep(topological(outputs), outputs, cotangents, leaves)
}

/**
 * The reverse sweep from fixed outputs to fixed leaves, as a function of the output cotangents: the graph is sorted
 * once, on the first call, and every call sweeps it in that order, with the values {@link backward} gives. This is the
 * form for a pullback called many times (a Jacobian's rows one at a time).
 *
 * @param outputs - Values of one reverse trace.
 * @param leaves - The leaves to return cotangents for.
 * @returns A function from one cotangent per output (`null` for zero) to one cotangent per leaf.
 * @throws OmaiError as {@link backward} does, when the returned function is called.
 * @concept reverse-mode-autodiff
 * @example
 * ```ts
 * import { reverseTrace, pullbackOf } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray } from 'omai-engine/tensor'
 * const t = reverseTrace(1)
 * const x = t.leafOf(tensor(3))
 * const y = mul(x, x)
 * const pullback = pullbackOf([y as never], [x])
 * toArray(pullback([tensor(1)])[0]) // => 6
 * toArray(pullback([tensor(2)])[0]) // => 12
 * ```
 */
export function pullbackOf(
  outputs: readonly ReverseValue[],
  leaves: readonly ReverseValue[],
): (cotangents: readonly MaybeZero[]) => Value[] {
  let sorted: { readonly order: readonly TapeNode[]; readonly size: number } | null = null
  return (cotangents) => {
    sorted ??= topological(outputs)
    return sweep(sorted, outputs, cotangents, leaves)
  }
}

/**
 * Whether a value belongs to a given reverse trace.
 *
 * @param x - Any value.
 * @param trace - The trace.
 * @returns `true` when `x` is a value of `trace`.
 * @example
 * ```ts
 * import { reverseTrace, isReverseValueOf } from 'omai-engine/autodiff'
 * import { tensor } from 'omai-engine/tensor'
 * const t = reverseTrace(1)
 * isReverseValueOf(t.leafOf(tensor(1)), t) // => true
 * ```
 */
export function isReverseValueOf(x: unknown, trace: ReverseTrace): x is ReverseValue {
  return isTraced(x) && x.trace === trace
}
