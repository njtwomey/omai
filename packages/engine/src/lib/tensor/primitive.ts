/**
 * Primitives, the operations everything else is built from: `definePrimitive` declares one with its kernel, its `jvp`
 * and `vjp` derivative rules and an optional batch rule, and `bind` applies it, dispatching to whichever transform
 * (reverse mode, forward mode, batching) is in progress. Symbolic zeros (`MaybeZero`) keep zero tangents and cotangents
 * from being materialised.
 */

import { OmaiError } from '../base/index.ts'
import type { Tensor } from './tensor.ts'
import { type Aval, isTraced, lift, type Trace, type Traced, type Value } from './traced.ts'

/** A kernel for one set of input shapes: the outputs of one step of a recording, from that step's inputs of a later call. */
export type FixedKernel = (inputs: readonly Tensor[]) => readonly Tensor[]

/** A cotangent or tangent that may be a symbolic zero (`null`), so zeros are never materialised needlessly. */
export type MaybeZero = Value | null

/** The batch axis of a value inside `vmap`: an axis of the underlying value, or `null` when every example shares it. */
export type BatchDim = number | null

/** What a batch rule returns: the batched outputs and the axis of each that indexes the examples. */
export interface BatchResult {
  readonly outputs: readonly Value[]
  readonly dims: readonly BatchDim[]
}

/**
 * The definition of a primitive operation: everything other operations are built from.
 *
 * - `abstractEval` gives output shapes and dtypes without computing anything.
 * - `impl` computes on concrete tensors (through the inputs' backend).
 * - `jvp` maps input tangents to output tangents; `vjp` maps output cotangents to input cotangents. Both are written
 *   with operations, so they are themselves differentiable (higher-order derivatives work). Reverse mode passes `vjp` a
 *   fifth argument, `needs`: `needs[j]` is `false` when nothing tracked depends on input `j` (a constant, or data), so
 *   its cotangent would be dropped; a rule may return `null` for those inputs without computing them, or ignore `needs`
 *   (a cotangent returned for an input that needs none is discarded).
 * - A primitive without `jvp`/`vjp` is not differentiable: differentiating through it raises `not-differentiable`,
 *   unless `zeroDerivative` says its derivative is zero everywhere it exists (comparisons, rounding, argmax).
 * - `fixed` is for compiled gradients: from the inputs of one recorded step (`constant[j]` says that input `j` is the
 *   same on every call) it returns a kernel for those shapes, which gives what `impl` gives, to the bit, and may write
 *   into storage of its own that its next call overwrites; `null` where it has none. A recording then calls `impl`.
 * - `batch` applies the primitive to a whole batch at once inside `vmap`: it receives the underlying inputs, the batch
 *   axis of each (`null` for inputs shared by every example; at least one is batched), the parameters and the batch
 *   size. Without it, `vmap` falls back to a loop over the examples (slice, apply, stack), which is always correct.
 *
 * @concept primitives
 */
export interface Primitive<P> {
  readonly name: string
  readonly abstractEval: (inputs: readonly Aval[], params: P) => readonly Aval[]
  readonly impl: (inputs: readonly Tensor[], params: P) => readonly Tensor[]
  readonly jvp?: (
    primals: readonly Value[],
    tangents: readonly MaybeZero[],
    params: P,
    outputs: readonly Value[],
  ) => readonly MaybeZero[]
  readonly vjp?: (
    cotangents: readonly MaybeZero[],
    inputs: readonly Value[],
    params: P,
    outputs: readonly Value[],
    needs?: readonly boolean[],
  ) => readonly MaybeZero[]
  readonly batch?: (inputs: readonly Value[], dims: readonly BatchDim[], params: P, size: number) => BatchResult
  readonly fixed?: (inputs: readonly Tensor[], params: P, constant: readonly boolean[]) => FixedKernel | null
  readonly zeroDerivative?: boolean
  /**
   * Whether the primitive is linear (or affine) in its inputs jointly, as `add`, `sum`, `reshape` or `slice` are:
   * Taylor mode then maps each coefficient of the input series through the `jvp` rule instead of needing a rule of its
   * own.
   */
  readonly linear?: boolean
  /** Describe the parameters for computation-graph labels. */
  readonly describe?: (params: P) => string
}

/**
 * Define a primitive. This is the extension point for new differentiable operations (special functions,
 * factorisations, solvers): give a kernel and derivative rules, and every transformation handles it.
 *
 * @param spec - The primitive's definition.
 * @returns The primitive, to be applied with {@link bind}.
 * @concept primitives
 * @index function Declare a new operation with its kernel and derivative rules.
 * @example
 * ```ts
 * import { definePrimitive, bind1, tensor, mul, toArray } from 'omai-engine/tensor'
 * const triple = definePrimitive<null>({
 *   name: 'triple',
 *   abstractEval: ([x]) => [x],
 *   impl: ([x]) => [x.backend.map(x, (v) => 3 * v, x.dtype)],
 *   jvp: (_p, [t]) => [t === null ? null : mul(t, 3)],
 *   vjp: ([g]) => [g === null ? null : mul(g, 3)],
 * })
 * toArray(bind1(triple, [tensor([1, 2])], null)) // => [3, 6]
 * ```
 */
export function definePrimitive<P>(spec: Primitive<P>): Primitive<P> {
  return Object.freeze({ ...spec })
}

/**
 * Apply a primitive. With concrete inputs it runs the kernel; with traced inputs it hands the operation to the trace of
 * the highest level among them, lifting the other inputs into that trace.
 *
 * @throws OmaiError with code `not-differentiable` when an input is a traced value whose transformation has finished
 *   (a tracer that escaped it).
 * @param primitive - The primitive.
 * @param inputs - Its inputs.
 * @param params - Its static parameters.
 * @returns Its outputs.
 * @concept primitives
 * @example
 * ```ts
 * import { bind, tensor } from 'omai-engine/tensor'
 * import { addPrimitive } from 'omai-engine/tensor'
 * bind(addPrimitive, [tensor(1), tensor(2)], null)[0].shape // => []
 * ```
 */
export function bind<P>(primitive: Primitive<P>, inputs: readonly Value[], params: P): readonly Value[] {
  let top: Trace | null = null
  for (const x of inputs) {
    if (!isTraced(x)) continue
    if (x.trace.finished === true) {
      throw new OmaiError(
        'not-differentiable',
        `primitive ${primitive.name}: a traced value was used after the transformation that created it had finished ` +
          '(an escaped tracer: a value from inside grad, jvp or vmap was stored or returned instead of being part of ' +
          'the result)',
        { primitive: primitive.name },
      )
    }
    if (top === null || x.trace.level > top.level) top = x.trace
  }
  if (top === null) return primitive.impl(inputs as readonly Tensor[], params)
  const trace = top
  const lifted: Traced[] = inputs.map((x) => lift(trace, x))
  return trace.process(primitive, lifted, params)
}

/**
 * Apply a single-output primitive (see {@link bind}).
 *
 * @param primitive - The primitive.
 * @param inputs - Its inputs.
 * @param params - Its static parameters.
 * @returns Its only output.
 * @example
 * ```ts
 * import { bind1, tensor, toArray, addPrimitive } from 'omai-engine/tensor'
 * toArray(bind1(addPrimitive, [tensor([1]), tensor([2])], null)) // => [3]
 * ```
 */
export function bind1<P>(primitive: Primitive<P>, inputs: readonly Value[], params: P): Value {
  const out = bind(primitive, inputs, params)
  const first = out[0]
  if (out.length !== 1 || first === undefined) {
    throw new OmaiError('value', `primitive ${primitive.name} has ${out.length} outputs; use bind`)
  }
  return first
}

/**
 * The `i`th element of a primitive's inputs, outputs or (co)tangents, with a clear error if it is missing. Rules use
 * this instead of destructuring so every access is checked.
 *
 * @param xs - The list.
 * @param i - The index.
 * @returns The element.
 * @throws OmaiError with code `value` when the list is too short.
 * @example
 * ```ts
 * import { arg } from 'omai-engine/tensor'
 * arg([10, 20], 1) // => 20
 * ```
 */
export function arg<T>(xs: readonly T[], i: number): T {
  if (i >= xs.length) throw new OmaiError('value', `expected at least ${i + 1} arguments, got ${xs.length}`)
  return xs[i] as T
}
