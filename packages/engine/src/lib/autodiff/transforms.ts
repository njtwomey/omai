/**
 * The JAX-style derivative transforms: `vjp`, `grad`, `valueAndGrad` and `gradAndAux` in reverse mode, `jvp` and
 * `linearize` in forward mode, Jacobians by either mode (`jacrev`, `jacfwd`, `jacobian`), and Hessians with
 * Hessian-vector and vector-Hessian products that never form the full matrix.
 *
 * @index function JAX-style grad, vjp, jvp, Jacobians and Hessians.
 */

import { isOmaiError, OmaiError } from '../base/index.ts'
import {
  type ArenaOptions,
  asTensor,
  eye,
  isFloat,
  isTraced,
  isValue,
  mul,
  ones,
  reshape,
  sizeOf,
  sum,
  type TensorLike,
  treeFlatten,
  treeUnflatten,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { withLevel } from './_level.ts'
import { scoped } from './_scope.ts'
import { expectSameAval } from './_validate.ts'
import { type ForwardValue, forwardTrace } from './forward.ts'
import { isReverseValueOf, pullbackOf, type ReverseTrace, type ReverseValue, reverseTrace } from './reverse.ts'
import { vmap } from './vmap.ts'

function checkFloatLeaves(leaves: readonly Value[], where: string): void {
  for (const leaf of leaves) {
    if (!isFloat(leaf.dtype)) {
      throw new OmaiError('dtype', `${where}: can only differentiate with respect to float values, got ${leaf.dtype}`)
    }
  }
}

// Flatten what a transformed function returned, with a message that says what was wrong with it: a Promise (an async
// function) is a record with no keys and would otherwise read as an empty tree.
function flattenOutput(result: unknown, where: string): ReturnType<typeof treeFlatten> {
  if (typeof result === 'object' && result !== null && typeof (result as { then?: unknown }).then === 'function') {
    throw new OmaiError('value', `${where}: the function must return a value (or a pytree of values), got a Promise`)
  }
  try {
    return treeFlatten(result)
  } catch (e) {
    if (isOmaiError(e, 'value')) {
      throw new OmaiError('value', `${where}: the function must return a value (or a pytree of values): ${e.message}`)
    }
    throw e
  }
}

// Replace the values of one reverse trace inside any nesting of arrays and plain records by their primals, the way the
// output of a transform is unwrapped; everything else (numbers, strings, class instances) is returned as it is.
function unwrapOwn(tree: unknown, trace: ReverseTrace): unknown {
  if (isReverseValueOf(tree, trace)) return tree.primal
  if (Array.isArray(tree)) return tree.map((child) => unwrapOwn(child, trace))
  if (typeof tree === 'object' && tree !== null && !isValue(tree)) {
    const proto = Object.getPrototypeOf(tree) as unknown
    if (proto === Object.prototype || proto === null) {
      return Object.fromEntries(Object.entries(tree).map(([k, v]) => [k, unwrapOwn(v, trace)]))
    }
  }
  return tree
}

/** Options for {@link vjp}. */
export interface VjpOptions {
  /** The function returns `[out, aux]`; `aux` is returned beside the output and is not differentiated. */
  readonly hasAux?: boolean
}

/**
 * Run a function and return its output with a function that maps output cotangents to input cotangents (like
 * `jax.vjp`). Inputs and outputs may be pytrees. A cotangent must have the shape and dtype of the output it belongs to,
 * and the cotangents must have the structure of the output; anything else is an error, not a silent broadcast.
 *
 * With `hasAux` the function returns `[out, aux]`: `aux` (any data, including values that depend on the input) is
 * returned unchanged beside the output, as concrete values at the top level and still carrying an outer transform's
 * trace inside a nested one.
 *
 * The primal values are kept by reference, not copied, so a tensor must not be modified in place between the call and
 * the pullback (tensors are immutable by contract; an in-place write changes the gradient silently).
 *
 * @param f - The function.
 * @param primals - Its input (a value or a pytree of values).
 * @param options - `hasAux`.
 * @returns The output, the pullback and (with `hasAux`) the auxiliary data.
 * @throws OmaiError with code `value` when `f` returns something that is not a value or a pytree of values, `shape`
 *   or `dtype` when a cotangent does not match its output.
 * @concept reverse-mode-autodiff
 * @index function Reverse-mode pullback.
 * @example
 * ```ts
 * import { vjp } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const { out, pullback } = vjp((x: Value) => mul(x, x), tensor([1, 2]))
 * toArray(pullback(tensor([1, 1])) as Value) // => [2, 4]
 * ```
 */
export function vjp<P, O>(
  f: (primals: P) => O,
  primals: P,
): { readonly out: O; readonly pullback: (cotangents: O) => P }
export function vjp<P, O, A>(
  f: (primals: P) => readonly [O, A],
  primals: P,
  options: { readonly hasAux: true },
): { readonly out: O; readonly pullback: (cotangents: O) => P; readonly aux: A }
export function vjp<P, O>(
  f: (primals: P) => unknown,
  primals: P,
  options: VjpOptions = {},
): { readonly out: O; readonly pullback: (cotangents: O) => P; readonly aux?: unknown } {
  const { leaves, def } = treeFlatten(primals)
  checkFloatLeaves(leaves, 'vjp')
  return withLevel((level) => {
    const trace = reverseTrace(level)
    const traced = leaves.map((l) => trace.leafOf(l))
    const returned = f(treeUnflatten(def, traced) as P)
    if (options.hasAux === true && !(Array.isArray(returned) && returned.length === 2)) {
      throw new OmaiError('value', 'vjp: with hasAux the function must return [out, aux]')
    }
    const result = options.hasAux === true ? (returned as readonly [unknown, unknown])[0] : returned
    const { leaves: outLeaves, def: outDef } = flattenOutput(result, 'vjp')
    const out = treeUnflatten(
      outDef,
      outLeaves.map((o) => (isReverseValueOf(o, trace) ? o.primal : o)),
    ) as O
    const tracked = outLeaves.map((o) => (isReverseValueOf(o, trace) ? o : null))
    // The graph is sorted once, on the first pullback; a pullback called again (a Jacobian's rows) reuses the order.
    const sweep = pullbackOf(
      tracked.filter((o): o is ReverseValue => o !== null),
      traced,
    )
    const pullback = (cotangents: O): P => {
      const cts = treeFlatten(cotangents).leaves
      if (cts.length !== outLeaves.length) {
        throw new OmaiError(
          'value',
          `vjp: the pullback needs one cotangent per output value (${outLeaves.length}), got ${cts.length}`,
        )
      }
      outLeaves.forEach((o, i) => {
        expectSameAval(cts[i] as Value, o, `vjp: the cotangent for output ${i}`)
      })
      const seeds = tracked.map((o, i) => (o === null ? null : (cts[i] ?? null))).filter((_, i) => tracked[i] !== null)
      return treeUnflatten(def, sweep(seeds)) as P
    }
    return options.hasAux === true
      ? { out, pullback, aux: unwrapOwn((returned as readonly [unknown, unknown])[1], trace) }
      : { out, pullback }
  })
}

/** Options for {@link valueAndGrad} and {@link grad}. */
export interface GradOptions extends ArenaOptions {
  /** The function returns `[value, aux]`; aux is passed through untouched. */
  readonly hasAux?: boolean
}

/**
 * Turn a scalar function of a pytree into one that returns its value and gradient (like `jax.value_and_grad`).
 * Differentiation happens only during this call: outside it, tensors carry no gradient machinery.
 *
 * @param f - A function from a pytree of values to a scalar value (or `[scalar, aux]` with `hasAux`).
 * @param options - `hasAux`, and `arena`: whether the call may run inside an arena of small arrays (default true; see
 *   `inArena`). With an arena, an array the function keeps outside the call needs `retain`.
 * @returns A function from a pytree to `{ value, grad, aux }`, where `grad` mirrors the input.
 * @throws OmaiError with code `shape` when `f` does not return a single-element value.
 * @concept reverse-mode-autodiff
 * @index function A function's value and gradient in one pass.
 * @example
 * ```ts
 * import { valueAndGrad } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const f = valueAndGrad((p: { w: Value }) => sum(mul(p.w, p.w)))
 * const { value, grad } = f({ w: tensor([1, 2]) })
 * toArray(value) // => 5
 * toArray(grad.w) // => [2, 4]
 * ```
 */
export function valueAndGrad<P>(
  f: (params: P) => Value | readonly [Value, unknown],
  options: GradOptions = {},
): (params: P) => { readonly value: Value; readonly grad: P; readonly aux: unknown } {
  return (params) =>
    scoped(() => {
      const { out, pullback, aux } =
        options.hasAux === true
          ? vjp((p: P) => f(p) as readonly [Value, unknown], params, { hasAux: true })
          : { ...vjp((p: P) => f(p) as Value, params), aux: undefined }
      if (!isValue(out)) {
        throw new OmaiError('value', 'grad: the function must return a value (a scalar tensor)')
      }
      if (sizeOf(out.shape) !== 1) {
        throw new OmaiError('shape', `grad: function must return a single value, got shape [${out.shape.join(', ')}]`)
      }
      const grad = pullback(ones(out.shape, { dtype: out.dtype }) as Value)
      return { value: out, grad, aux }
    }, options)
}

/**
 * The gradient of a scalar function of a pytree (like `jax.grad`).
 *
 * @param f - A function from a pytree of values to a scalar value.
 * @param options - `hasAux` and `arena` (see {@link valueAndGrad}).
 * @returns A function from a pytree to its gradient (same structure).
 * @concept reverse-mode-autodiff
 * @index function Gradient of a scalar function of a pytree, like jax.grad.
 * @example
 * ```ts
 * import { grad } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(grad((x: Value) => mul(x, x))(tensor(3))) // => 6
 * ```
 */
export function grad<P>(
  f: (params: P) => Value | readonly [Value, unknown],
  options: GradOptions = {},
): (params: P) => P {
  const vg = valueAndGrad(f, options)
  return (params) => vg(params).grad
}

/**
 * The gradient of a function that also returns auxiliary data (like `jax.grad(f, has_aux=True)`): `f` returns
 * `[value, aux]`, the gradient is taken of `value`, and `aux` (any data: metrics, updated state) is passed through.
 *
 * @param f - A function from a pytree of values to `[scalar, aux]`.
 * @param options - `arena`: whether the call may run inside an arena of small arrays (default true; see {@link valueAndGrad}).
 * @returns A function from a pytree to `{ grad, aux }`, where `grad` mirrors the input.
 * @concept reverse-mode-autodiff
 * @example
 * ```ts
 * import { gradAndAux } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const f = gradAndAux((x: Value) => [sum(mul(x, x)), { size: x.shape[0] }] as const)
 * const { grad, aux } = f(tensor([1, 2]))
 * toArray(grad) // => [2, 4]
 * aux // => { size: 2 }
 * ```
 */
export function gradAndAux<P, A>(
  f: (params: P) => readonly [Value, A],
  options: ArenaOptions = {},
): (params: P) => { readonly grad: P; readonly aux: A } {
  const vg = valueAndGrad(f, { ...options, hasAux: true })
  return (params) => {
    const { grad: g, aux } = vg(params)
    return { grad: g, aux: aux as A }
  }
}

/**
 * Forward-mode derivative: the output of `f` at `primals` and its directional derivative along `tangents` (like
 * `jax.jvp`). Inputs and outputs may be pytrees.
 *
 * @param f - The function.
 * @param primals - The point.
 * @param tangents - The direction, with the structure of `primals`.
 * @param options - `arena`: whether the call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns The output and its tangent.
 * @concept forward-mode-autodiff
 * @index function Forward-mode derivative.
 * @example
 * ```ts
 * import { jvp } from 'omai-engine/autodiff'
 * import { sin, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(jvp((x: Value) => sin(x), tensor(0), tensor(1)).tangent as Value) // => 1
 * ```
 */
export function jvp<P, O>(
  f: (primals: P) => O,
  primals: P,
  tangents: P,
  options: ArenaOptions = {},
): { readonly out: O; readonly tangent: O } {
  return scoped(() => jvpOf(f, primals, tangents), options)
}

function jvpOf<P, O>(f: (primals: P) => O, primals: P, tangents: P): { readonly out: O; readonly tangent: O } {
  const { leaves, def } = treeFlatten(primals)
  const tleaves = treeFlatten(tangents).leaves
  checkFloatLeaves(leaves, 'jvp')
  if (tleaves.length !== leaves.length) {
    throw new OmaiError(
      'value',
      `jvp: the tangents must have the structure of the primals (${leaves.length} values), got ${tleaves.length}`,
    )
  }
  leaves.forEach((l, i) => {
    expectSameAval(tleaves[i] as Value, l, `jvp: the tangent for input ${i}`)
  })
  return withLevel((level) => {
    const trace = forwardTrace(level)
    const traced = leaves.map((l, i) => trace.dual(l, tleaves[i] ?? null))
    const result = f(treeUnflatten(def, traced) as P)
    const { leaves: outLeaves, def: outDef } = flattenOutput(result, 'jvp')
    const ours = (o: Value): o is ForwardValue => isTraced(o) && o.trace === trace
    const out = treeUnflatten(
      outDef,
      outLeaves.map((o) => (ours(o) ? o.primal : o)),
    ) as O
    const tangent = treeUnflatten(
      outDef,
      outLeaves.map((o) => {
        const t = ours(o) ? o.tangent : null
        return t ?? zeros(o.shape, { dtype: o.dtype })
      }),
    ) as O
    return { out, tangent }
  })
}

// The unit vectors e_1, ..., e_n of a shape with n elements as one batch `[n, ...shape]`: the directions a Jacobian's
// columns (or rows) are pushed along, all at once.
function basisBatch(shape: readonly number[], dtype: Value['dtype']): Value {
  const n = sizeOf(shape)
  return reshape(eye(n, n, 0, { dtype }), [n, ...shape])
}

/**
 * The Jacobian by reverse mode: one pullback per output element (efficient when outputs are few). The pullbacks run as
 * one batch (`vmap` over the unit cotangents, as `jax.jacrev`): the reverse sweep runs once and each rule once for all
 * rows, with the same values as one sweep per row. Inside a reverse-mode transform the rows are batched too: the gradient
 * of a function that takes a Jacobian shares one forward pass between the rows, so it adds its sums in another order
 * than one pass per row would, and its last bits can differ (a few units of rounding relative to the largest entry).
 *
 * @param f - A function of one value.
 * @param options - `arena`: whether a call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns A function returning the Jacobian with shape `[...outShape, ...inShape]`.
 * @concept jacobian
 * @index function Jacobian by reverse mode.
 * @example
 * ```ts
 * import { jacrev } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(jacrev((x: Value) => mul(x, tensor([2, 3])))(tensor([1, 1]))) // => [[2, 0], [0, 3]]
 * ```
 */
export function jacrev(f: (x: Value) => Value, options: ArenaOptions = {}): (x: TensorLike) => Value {
  return (input) =>
    scoped(() => {
      const x = asTensor(input)
      const { out, pullback } = vjp(f, x)
      const n = sizeOf(out.shape)
      if (n === 0) return reshape(zeros([0]), [...out.shape, ...x.shape])
      const rows = vmap(pullback)(basisBatch(out.shape, out.dtype))
      return reshape(rows, [...out.shape, ...x.shape])
    }, options)
}

/**
 * The Jacobian by forward mode: one tangent per input element (efficient when inputs are few). The tangents run as one
 * batch (`vmap` of `jvp` over the unit vectors, as `jax.jacfwd`): `f` runs once and each rule once for all columns,
 * with the same values as one pass per column. Inside a reverse-mode transform the columns are batched too: the gradient
 * of a function that takes a Jacobian shares that one pass between the columns, so it adds its sums in another order
 * than one pass per column would, and its last bits can differ (a few units of rounding relative to the largest entry).
 *
 * @param f - A function of one value.
 * @param options - `arena`: whether a call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns A function returning the Jacobian with shape `[...outShape, ...inShape]`.
 * @concept jacobian
 * @index function Jacobian by forward mode.
 * @example
 * ```ts
 * import { jacfwd } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(jacfwd((x: Value) => mul(x, x))(tensor([1, 2]))) // => [[2, 0], [0, 4]]
 * ```
 */
export function jacfwd(f: (x: Value) => Value, options: ArenaOptions = {}): (x: TensorLike) => Value {
  return (input) =>
    scoped(() => {
      const x = asTensor(input)
      const n = sizeOf(x.shape)
      if (n === 0) {
        // The output's shape comes from a forward pass; an input with no elements has no column to read it from.
        const outShape = jvp(f, x, zeros(x.shape, { dtype: x.dtype })).out.shape
        return reshape(zeros([...outShape, 0]), [...outShape, ...x.shape])
      }
      // Columns are d out / d x_i: the batch axis goes last.
      const columns = vmap((t: Value) => jvp(f, x, t).tangent, 0, -1)(basisBatch(x.shape, x.dtype))
      return reshape(columns, [...columns.shape.slice(0, -1), ...x.shape])
    }, options)
}

/**
 * The Jacobian of a function of one value (forward mode when the input is smaller than the output, else reverse).
 *
 * @param f - A function of one value.
 * @param options - `arena`: whether a call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns A function returning the Jacobian with shape `[...outShape, ...inShape]`.
 * @concept jacobian
 * @index function Jacobian of a function.
 * @example
 * ```ts
 * import { jacobian } from 'omai-engine/autodiff'
 * import { sum, mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(jacobian((x: Value) => sum(mul(x, x)))(tensor([1, 2]))) // => [2, 4]
 * ```
 */
export function jacobian(f: (x: Value) => Value, options: ArenaOptions = {}): (x: TensorLike) => Value {
  return (input) =>
    scoped(() => {
      const x = asTensor(input)
      const out = f(x)
      return sizeOf(x.shape) <= sizeOf(out.shape) ? jacfwd(f)(x) : jacrev(f)(x)
    }, options)
}

/** Options for {@link hessian}. */
export interface HessianOptions extends ArenaOptions {
  /**
   * `'forward'` (the default) is forward over reverse: the gradient pushed forward along every input direction, all
   * directions in one batched pass; `'reverse'` is reverse over reverse: the gradient pulled back along every input
   * direction in one batched backward pass, which needs no forward-mode rule anywhere in the function.
   */
  readonly mode?: 'forward' | 'reverse'
}

/**
 * The Hessian of a scalar function of one value, by forward mode over reverse mode (or reverse over reverse with
 * `mode: 'reverse'`).
 *
 * @param f - A scalar function of one value.
 * @param options - `mode`, and `arena` (whether a call may run inside an arena of small arrays; default true).
 * @returns A function returning the Hessian with shape `[...inShape, ...inShape]`.
 * @concept hessian
 * @index function Hessian of a scalar function, forward over reverse.
 * @example
 * ```ts
 * import { hessian } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(hessian((x: Value) => sum(mul(mul(x, x), x)))(tensor([1, 2]))) // => [[6, 0], [0, 12]]
 * ```
 */
export function hessian(f: (x: Value) => Value, options: HessianOptions = {}): (x: TensorLike) => Value {
  const gradient = grad(f) as (x: Value) => Value
  const arena: ArenaOptions = options.arena === undefined ? {} : { arena: options.arena }
  return options.mode === 'reverse' ? jacrev(gradient, arena) : jacfwd(gradient, arena)
}

/**
 * A Hessian-vector product without forming the Hessian (forward over reverse).
 *
 * @param f - A scalar function of one value.
 * @param x - The point.
 * @param v - The vector, with the shape of `x`.
 * @param options - `arena`: whether the call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns `H(x) v`.
 * @concept hessian
 * @index function Hessian-vector product.
 * @example
 * ```ts
 * import { hvp } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(hvp((x: Value) => sum(mul(mul(x, x), x)), tensor([1, 2]), tensor([1, 0]))) // => [6, 0]
 * ```
 */
export function hvp(f: (x: Value) => Value, x: TensorLike, v: TensorLike, options: ArenaOptions = {}): Value {
  return jvp(grad(f) as (x: Value) => Value, asTensor(x), asTensor(v), options).tangent
}

/**
 * A vector-Hessian product `v^T H(x)` without forming the Hessian, by reverse mode over reverse mode (like
 * `torch.autograd.functional.vhp`): the gradient of `<grad f(x), v>`. For a twice continuously differentiable `f` the
 * Hessian is symmetric and this equals {@link hvp}; the two differ in cost profile (two reverse sweeps here, one
 * forward over one reverse there).
 *
 * @param f - A scalar function of one value.
 * @param x - The point.
 * @param v - The vector, with the shape of `x`.
 * @param options - `arena`: whether the call may run inside an arena of small arrays (default true; see `inArena`).
 * @returns `v^T H(x)`, with the shape of `x`.
 * @concept hessian
 * @example
 * ```ts
 * import { vhp } from 'omai-engine/autodiff'
 * import { mul, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(vhp((x: Value) => sum(mul(mul(x, x), x)), tensor([1, 2]), tensor([1, 0]))) // => [6, 0]
 * ```
 */
export function vhp(f: (x: Value) => Value, x: TensorLike, v: TensorLike, options: ArenaOptions = {}): Value {
  const direction = asTensor(v)
  const gf = grad(f) as (y: Value) => Value
  return grad((y: Value) => sum(mul(gf(y), direction)), options)(asTensor(x))
}

/**
 * A function's output and its linear map at a point: the tangent function re-evaluates the forward pass along any
 * direction.
 *
 * @param f - A function of one value.
 * @param x - The point.
 * @returns The output and `tangentAt(t)`.
 * @concept forward-mode-autodiff
 * @index function A function's output and its linear map.
 * @example
 * ```ts
 * import { linearize } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const { tangentAt } = linearize((x: Value) => mul(x, x), tensor(3))
 * toArray(tangentAt(tensor(1))) // => 6
 * ```
 */
export function linearize(
  f: (x: Value) => Value,
  x: TensorLike,
): { readonly out: Value; readonly tangentAt: (t: TensorLike) => Value } {
  const point = asTensor(x)
  return { out: f(point), tangentAt: (t) => jvp(f, point, asTensor(t)).tangent }
}
