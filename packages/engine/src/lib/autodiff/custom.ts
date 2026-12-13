/**
 * Ways to override or shape differentiation: functions with hand-written reverse or forward rules (`customVjp` and
 * `customJvp`, as in JAX), `stopGradient`, gradient checkpointing (`checkpoint`, which recomputes the forward pass in
 * the backward pass to save memory, with policies for what to keep), and the straight-through estimator for rounding
 * and other piecewise-constant steps.
 */

import { isOmaiError, OmaiError } from '../base/index.ts'
import {
  add,
  arg,
  asTensor,
  type BatchDim,
  type BatchResult,
  bind,
  definePrimitive,
  isFloat,
  isTraced,
  type MaybeZero,
  matmulPrimitive,
  moveBatchAxis,
  mul,
  neg,
  type Primitive,
  stopGradient as stopGradientOp,
  sub,
  sum,
  type TensorLike,
  type Trace,
  type Traced,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { claimTrace, withLevel } from './_level.ts'
import { jvp as jvpTransform, vjp as vjpTransform } from './transforms.ts'
import { vmap } from './vmap.ts'

// The functions these primitives run (`forward`, the checkpointed `f`) execute inside the kernel, on concrete tensors. If
// one of them reads a value of a transform that is still running (a `grad`, `jvp` or `vmap` variable captured by
// closure), the operation lands in that transform, the result is a traced value, and it would leave the primitive as if
// it were data: the derivative with respect to the captured value is dropped or an escaped tracer is returned. Inputs
// are always concrete here, so a traced result can only come from a captured value. `closedOver` marks the error so
// `checkpoint` can recognise its own.
function rejectClosedOver(outputs: readonly Value[], owner: unknown, what: string, name: string): void {
  if (!outputs.some((o) => isTraced(o))) return
  throw new OmaiError(
    'not-differentiable',
    `${what} ${name}: its function closes over a value that is being differentiated (or batched) by an enclosing ` +
      'transform, so the result would not depend on it correctly; pass that value as an input of the function instead',
    { primitive: name, closedOver: owner },
  )
}

// The forward-mode rule of a `customVjp` that has none of its own. The reverse rule is the linear map g -> J^T g (it is
// written with operations, so it can be differentiated with respect to g), and the tangent J t is its transpose: the
// pullback of the input tangents through it. This is how the function stays differentiable in forward mode, under
// `hessian` (forward over reverse) and `jvp`, from the one rule the author wrote; it agrees with the reverse rule by
// construction, as the rule defines the derivative.
function transposedTangent(
  spec: CustomVjpSpec,
  inputs: readonly Value[],
  tangents: readonly MaybeZero[],
  out: Value,
): MaybeZero {
  const wrt = floatIndices(inputs).filter((i) => tangents[i] !== null && tangents[i] !== undefined)
  if (wrt.length === 0) return null
  const cotangents = (g: Value): Value[] => {
    const cts = spec.vjp(g, inputs, out)
    return wrt.map((i) => {
      const input = arg(inputs, i)
      return cts[i] ?? zeros(input.shape, { dtype: input.dtype })
    })
  }
  const { pullback } = vjpTransform(cotangents, zeros(out.shape, { dtype: out.dtype }))
  return pullback(wrt.map((i) => arg(tangents, i) as Value)) as Value
}

// Which inputs of a batched call carry the batch (on axis 0 once moved there), as `vmap`'s in-axes.
type BatchAxes = readonly (0 | null)[]

// The batch rule of a function with a custom rule (`customVjp`, `customJvp`): the same kind of function of whole batches,
// whose forward function and rules are the originals mapped by `vmap` over axis 0, built once per pattern of batched
// inputs. A forward function written with operations then runs once for the whole batch through their batch rules; one
// that reads concrete values (a solver, a kernel on plain arrays) is mapped by `vmap`'s loop over the examples, which is
// what the per-example fallback did. The batched function has the custom rules too, so the derivatives of a vectorised
// call (`grad` of a `vmap`) use them.
function customBatch(
  inputs: readonly Value[],
  dims: readonly BatchDim[],
  size: number,
  built: Map<string, (...inputs: Value[]) => Value>,
  build: (axes: BatchAxes) => (...inputs: Value[]) => Value,
): BatchResult {
  const axes: BatchAxes = dims.map((d) => (d === null ? null : 0))
  const pattern = axes.map((a) => (a === null ? '-' : 'b')).join('')
  let batched = built.get(pattern)
  if (batched === undefined) {
    batched = build(axes)
    built.set(pattern, batched)
  }
  const front = inputs.map((x, i) => {
    const d = dims[i] ?? null
    return d === null ? x : moveBatchAxis(x, d, 0, size)
  })
  return { outputs: [batched(...front)], dims: [0] }
}

// A custom jvp rule mapped over a batch: tangents of shared inputs are shared too, and a zero tangent stays `null`.
function batchedJvp(
  jvpRule: (inputs: readonly Value[], tangents: readonly MaybeZero[], output: Value) => MaybeZero,
  axes: BatchAxes,
): (inputs: readonly Value[], tangents: readonly MaybeZero[], output: Value) => MaybeZero {
  return (inputs, tangents, output) => {
    const given = inputs.map((_, i) => tangents[i] !== null && tangents[i] !== undefined)
    if (!given.some((g) => g)) return null
    const m = inputs.length
    const rule = (out: Value, ...rest: Value[]): Value => {
      let k = m
      const ts = given.map((g) => (g ? (rest[k++] as Value) : null))
      return jvpRule(rest.slice(0, m), ts, out) ?? zeros(out.shape, { dtype: out.dtype })
    }
    const ts = tangents.filter((t): t is Value => t !== null && t !== undefined)
    return vmap(rule, [0, ...axes, ...axes.filter((_, i) => given[i])])(output, ...inputs, ...ts)
  }
}

/** The definition of a function with a hand-written reverse-mode rule. */
export interface CustomVjpSpec {
  readonly name: string
  /** The function itself, on values (it may use any operations). */
  readonly forward: (...inputs: Value[]) => Value
  /** Cotangents of the inputs, given the output cotangent, the inputs and the output. `null` means zero. */
  readonly vjp: (cotangent: Value, inputs: readonly Value[], output: Value) => readonly MaybeZero[]
  /**
   * An optional forward-mode rule. Without it the forward-mode derivative is the transpose of `vjp` (the pullback of the
   * input tangents through the reverse rule, which must then be written with operations, linear in the cotangent), so
   * `jvp`, `jacfwd`, `hessian` and `hvp` work through the function.
   */
  readonly jvp?: (inputs: readonly Value[], tangents: readonly MaybeZero[], output: Value) => MaybeZero
}

/**
 * Define a function with a custom derivative rule (like `jax.custom_vjp`). The forward pass runs as written; when
 * differentiated, the given rule replaces differentiation through its internals. This is how factorisations, solvers
 * and numerically delicate functions get exact, stable derivatives.
 *
 * The rule says how the output depends on the function's *inputs* only. The forward function must therefore not close
 * over a value that an enclosing `grad`, `jvp` or `vmap` is differentiating or batching (JAX has the same restriction):
 * the derivative with respect to such a value is not specified by the rule, so the call throws `not-differentiable`
 * instead of returning a wrong result. Pass the value as an input. Constants captured by closure are fine.
 *
 * @param spec - Name, forward function, vjp rule and optional jvp rule.
 * @returns The function, usable inside and outside transformations.
 * @throws OmaiError with code `not-differentiable` when the forward function closes over a differentiated value.
 * @concept custom-derivatives
 * @index function Define a function with a hand-written reverse rule.
 * @example
 * ```ts
 * import { customVjp, grad } from 'omai-engine/autodiff'
 * import { log1p, exp, mul, sigmoid, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const softplus = customVjp({
 *   name: 'softplus',
 *   forward: (x) => log1p(exp(x)),
 *   vjp: (g, [x]) => [mul(g, sigmoid(x as Value))],
 * })
 * toArray(grad(softplus)(tensor(0))) // => 0.5
 * ```
 */
export function customVjp(spec: CustomVjpSpec): (...inputs: Value[]) => Value {
  const built = new Map<string, (...inputs: Value[]) => Value>()
  // The cotangents of a batched call: the rule mapped over the examples, summed over them for a shared input.
  const batchedVjp =
    (axes: BatchAxes): CustomVjpSpec['vjp'] =>
    (g, inputs, output) => {
      let present: readonly boolean[] = []
      const rule = (gi: Value, out: Value, ...xs: Value[]): Value[] => {
        const cts = spec.vjp(gi, xs, out)
        present = xs.map((_, i) => cts[i] !== null && cts[i] !== undefined)
        return cts.filter((c): c is Value => c !== null && c !== undefined)
      }
      const cts = vmap(rule, [0, 0, ...axes])(g, output, ...inputs)
      let k = 0
      return inputs.map((_, i) => {
        if (present[i] !== true) return null
        const c = cts[k++] as Value
        return axes[i] === null ? sum(c, 0) : c
      })
    }
  const batched = (axes: BatchAxes): ((...inputs: Value[]) => Value) =>
    customVjp({
      name: spec.name,
      forward: vmap(spec.forward, axes),
      vjp: batchedVjp(axes),
      ...(spec.jvp === undefined ? {} : { jvp: batchedJvp(spec.jvp, axes) }),
    })
  const primitive: Primitive<null> = definePrimitive<null>({
    name: spec.name,
    abstractEval: (avals) => {
      const out = spec.forward(...avals.map((a) => zeros(a.shape, { dtype: a.dtype })))
      rejectClosedOver([out], primitive, 'customVjp', spec.name)
      return [{ shape: out.shape, dtype: out.dtype }]
    },
    impl: (inputs) => {
      const out = spec.forward(...inputs)
      rejectClosedOver([out], primitive, 'customVjp', spec.name)
      return [out as never]
    },
    vjp: (gs, inputs, _p, outs) => {
      const g = arg(gs, 0)
      return g === null ? inputs.map(() => null) : spec.vjp(g, inputs, arg(outs, 0))
    },
    jvp: (inputs, ts, _p, outs) => [
      spec.jvp === undefined ? transposedTangent(spec, inputs, ts, arg(outs, 0)) : spec.jvp(inputs, ts, arg(outs, 0)),
    ],
    batch: (inputs, dims, _p, size) => customBatch(inputs, dims, size, built, batched),
  })
  return (...inputs) => arg(bind(primitive, inputs, null), 0)
}

/**
 * The identity function with a zero derivative (an alias of the tensor operation, here for discoverability).
 *
 * @param x - Input.
 * @returns `x`, treated as a constant by differentiation.
 * @concept stop-gradient
 * @index function Identity with zero derivative.
 * @example
 * ```ts
 * import { stopGradient, grad } from 'omai-engine/autodiff'
 * import { mul, tensor, toArray, type Value } from 'omai-engine/tensor'
 * toArray(grad((x: Value) => mul(x, stopGradient(x)))(tensor(3))) // => 3
 * ```
 */
export function stopGradient(x: TensorLike): Value {
  return stopGradientOp(x)
}

/** The definition of a function with a hand-written forward-mode rule. */
export interface CustomJvpSpec {
  readonly name: string
  /** The function itself, on values (it may use any operations). */
  readonly forward: (...inputs: Value[]) => Value
  /** The output tangent, given the inputs, their tangents (`null` for zero) and the output; linear in the tangents. */
  readonly jvp: (inputs: readonly Value[], tangents: readonly MaybeZero[], output: Value) => MaybeZero
}

function zerosOf(xs: readonly { readonly shape: readonly number[]; readonly dtype: Value['dtype'] }[]): Value[] {
  return xs.map((a) => zeros(a.shape, { dtype: a.dtype }))
}

function floatIndices(xs: readonly Value[]): number[] {
  return xs.map((x, i) => (isFloat(x.dtype) ? i : -1)).filter((i) => i >= 0)
}

/**
 * Define a function with a custom forward-mode rule (like `jax.custom_jvp`). Forward mode uses the rule directly;
 * reverse mode transposes it: the rule is linear in the tangents, so its pullback (reverse mode over the rule itself)
 * is the vector-Jacobian product. One rule gives both modes, and higher orders, as long as it is written with
 * operations.
 *
 * As for {@link customVjp}, the forward function must not close over a value that an enclosing transform is
 * differentiating or batching; the call throws `not-differentiable` instead of dropping that dependence.
 *
 * @param spec - Name, forward function and jvp rule.
 * @returns The function, usable inside and outside transformations.
 * @throws OmaiError with code `not-differentiable` when the forward function closes over a differentiated value.
 * @concept custom-derivatives
 * @index function Function with a custom forward rule.
 * @example
 * ```ts
 * import { customJvp, grad, jvp } from 'omai-engine/autodiff'
 * import { add, exp, log, mul, sigmoid, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const softplus = customJvp({
 *   name: 'softplus',
 *   forward: (x) => log(add(exp(x), 1)),
 *   jvp: ([x], [t]) => (t === null || t === undefined ? null : mul(t, sigmoid(x as Value))),
 * })
 * toArray(grad(softplus)(tensor(0))) // => 0.5
 * toArray(jvp(softplus, tensor(0), tensor(2)).tangent) // => 1
 * ```
 */
export function customJvp(spec: CustomJvpSpec): (...inputs: Value[]) => Value {
  const built = new Map<string, (...inputs: Value[]) => Value>()
  const batched = (axes: BatchAxes): ((...inputs: Value[]) => Value) =>
    customJvp({ name: spec.name, forward: vmap(spec.forward, axes), jvp: batchedJvp(spec.jvp, axes) })
  const primitive: Primitive<null> = definePrimitive<null>({
    name: spec.name,
    abstractEval: (avals) => {
      const out = spec.forward(...zerosOf(avals))
      rejectClosedOver([out], primitive, 'customJvp', spec.name)
      return [{ shape: out.shape, dtype: out.dtype }]
    },
    impl: (inputs) => {
      const out = spec.forward(...inputs)
      rejectClosedOver([out], primitive, 'customJvp', spec.name)
      return [out as never]
    },
    jvp: (inputs, ts, _p, outs) => [spec.jvp(inputs, ts, arg(outs, 0))],
    vjp: (gs, inputs, _p, outs) => {
      const g = arg(gs, 0)
      if (g === null) return inputs.map(() => null)
      const out = arg(outs, 0)
      const wrt = floatIndices(inputs)
      const linear = (ts: readonly Value[]): Value => {
        const full = inputs.map((_, i) => {
          const k = wrt.indexOf(i)
          return k < 0 ? null : (ts[k] ?? null)
        })
        return spec.jvp(inputs, full, out) ?? zeros(out.shape, { dtype: out.dtype })
      }
      const cts = vjpTransform(linear, zerosOf(wrt.map((i) => arg(inputs, i)))).pullback(g)
      return inputs.map((_, i) => {
        const k = wrt.indexOf(i)
        return k < 0 ? null : (cts[k] ?? null)
      })
    },
    batch: (inputs, dims, _p, size) => customBatch(inputs, dims, size, built, batched),
  })
  return (...inputs) => arg(bind(primitive, inputs, null), 0)
}

/**
 * Which intermediate results {@link checkpoint} keeps from the forward pass instead of recomputing: none (the default,
 * the most memory saved), the outputs of matrix products (the expensive part of most networks), all of them (no
 * rematerialisation), or those of the primitives a predicate selects.
 */
export type CheckpointPolicy = 'nothing' | 'matmuls' | 'everything' | ((primitive: Primitive<unknown>) => boolean)

/** Options for {@link checkpoint}. */
export interface CheckpointOptions {
  /** What to save from the forward pass (default `'nothing'`). */
  readonly policy?: CheckpointPolicy
  /** A name for computation graphs (default `'checkpoint'`). */
  readonly name?: string
}

function saveablePredicate(policy: CheckpointPolicy): (primitive: Primitive<unknown>) => boolean {
  if (typeof policy === 'function') return policy
  if (policy === 'matmuls') return (p) => p === (matmulPrimitive as Primitive<unknown>)
  return () => policy === 'everything'
}

interface ResidualValue extends Traced {
  readonly primal: Value
}

interface ResidualTrace extends Trace {
  replaying: boolean
  unwrap(x: Value): Value
}

// A trace that records the outputs of saveable primitives, or hands recorded outputs back in the same order while it is
// replaying. During the recomputation it sits below the reverse trace, so derivative rules still see the right primal
// values; it stops replaying once the forward pass has been recomputed. Its values carry their primal, so functions
// that read concrete values (`primalOf`) still work inside a checkpoint.
function residualTrace(
  level: number,
  saveable: (primitive: Primitive<unknown>) => boolean,
  saved: Value[],
  mode: 'record' | 'replay',
): ResidualTrace {
  let cursor = 0
  const trace: ResidualTrace = {
    level,
    replaying: mode === 'replay',
    lift: (x) => make(x),
    unwrap: (x) => (isTraced(x) && x.trace === trace ? (x as ResidualValue).primal : x),
    process: <P>(primitive: Primitive<P>, inputs: readonly Traced[], params: P): readonly Value[] => {
      const values = inputs.map((x) => (x as ResidualValue).primal)
      if (!saveable(primitive as Primitive<unknown>)) return bind(primitive, values, params).map(make)
      if (!trace.replaying) {
        const outs = bind(primitive, values, params)
        if (mode === 'record') saved.push(...outs)
        return outs.map(make)
      }
      const count = primitive.abstractEval(values, params).length
      const outs = saved.slice(cursor, cursor + count)
      cursor += count
      return outs.map(make)
    },
  }
  function make(primal: Value): ResidualValue {
    return { kind: 'traced', dtype: primal.dtype, shape: primal.shape, trace, primal }
  }
  return claimTrace(trace)
}

/**
 * Rematerialisation (gradient checkpointing, like `jax.checkpoint`): the forward pass keeps only the inputs and the
 * output of `f`, plus whatever the policy saves, and the backward pass recomputes `f` to differentiate it. Memory falls
 * from every intermediate of `f` to its inputs, for the cost of a second forward pass; values and derivatives are
 * unchanged. Forward mode differentiates `f` directly. The derivatives of derivatives are right under every policy.
 *
 * `f` should take what it differentiates as inputs. If it closes over a value that an enclosing `grad`, `jvp` or
 * `vmap` is differentiating or batching (parameters captured by a layer function, say), it cannot be rematerialised
 * from its inputs alone, so the call is evaluated directly instead: the same values and derivatives, without the
 * memory saving.
 *
 * @param f - The function to rematerialise.
 * @param options - The policy for what to save, and a name.
 * @returns The checkpointed function.
 * @concept rematerialisation
 * @index function Gradient checkpointing: recompute the forward pass instead of storing it.
 * @example
 * ```ts
 * import { checkpoint, grad } from 'omai-engine/autodiff'
 * import { matmul, sum, tanh, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const w = tensor([[1, 0], [0, 2]])
 * const layer = checkpoint((x) => tanh(matmul(x, w)), { policy: 'matmuls' })
 * toArray(grad((x: Value) => sum(layer(x)))(tensor([0, 0]))) // => [1, 2]
 * ```
 */
export function checkpoint(
  f: (...inputs: Value[]) => Value,
  options: CheckpointOptions = {},
): (...inputs: Value[]) => Value {
  const saveable = saveablePredicate(options.policy ?? 'nothing')
  // The forward pass with the residuals the policy keeps: [output, ...saved].
  const record = (inputs: readonly Value[]): Value[] =>
    withLevel((level) => {
      const saved: Value[] = []
      const trace = residualTrace(level, saveable, saved, 'record')
      const out = trace.unwrap(f(...inputs.map((x) => trace.lift(x))))
      return [out, ...saved]
    })
  // Substitute the differentiated inputs into the full argument list.
  const withInputs = (all: readonly Value[], wrt: readonly number[], xs: readonly Value[]): Value[] =>
    all.map((x, i) => {
      const k = wrt.indexOf(i)
      return k < 0 ? x : (xs[k] ?? x)
    })
  const name = options.name ?? 'checkpoint'
  const primitive: Primitive<null> = definePrimitive<null>({
    name,
    abstractEval: (avals) => {
      const outs = record(zerosOf(avals))
      rejectClosedOver(outs, primitive, 'checkpoint', name)
      return outs.map((v) => ({ shape: v.shape, dtype: v.dtype }))
    },
    impl: (inputs) => {
      const outs = record(inputs)
      rejectClosedOver(outs, primitive, 'checkpoint', name)
      return outs as never
    },
    // Forward mode differentiates the whole forward pass, `[output, ...saved]`, so the values the policy saves carry
    // their own tangents. (Taking them as constants would be wrong at second order: under an outer transform the saved
    // values are functions of the input, and the recomputation reads them.)
    jvp: (inputs, ts, _p, outs) => {
      const wrt = floatIndices(inputs).filter((i) => ts[i] !== null && ts[i] !== undefined)
      if (wrt.length === 0) return outs.map(() => null)
      return jvpTransform(
        (xs: readonly Value[]) => record(withInputs(inputs, wrt, xs)),
        wrt.map((i) => arg(inputs, i)),
        wrt.map((i) => arg(ts, i) as Value),
      ).tangent
    },
    vjp: (gs, inputs, _p, outs) => {
      if (gs.every((g) => g === null)) return inputs.map(() => null)
      const wrt = floatIndices(inputs)
      const pick = (cts: readonly Value[]): MaybeZero[] =>
        inputs.map((_, i) => {
          const k = wrt.indexOf(i)
          return k < 0 ? null : (cts[k] ?? null)
        })
      // A cotangent on a saved value means something downstream reads it: at second order the first-order rule
      // recomputes from the saved values, and the outer transform differentiates that. Their dependence on the inputs
      // must be differentiated too, so differentiate the whole forward pass `[output, ...saved]` (nothing is saved on
      // the way: this path is for derivatives of derivatives).
      if (gs.slice(1).some((g) => g !== null)) {
        const { pullback } = vjpTransform(
          (xs: readonly Value[]) => record(withInputs(inputs, wrt, xs)),
          wrt.map((i) => arg(inputs, i)),
        )
        return pick(pullback(outs.map((o, k) => gs[k] ?? zeros(o.shape, { dtype: o.dtype }))))
      }
      const g = arg(gs, 0) as Value
      return withLevel((level) => {
        const trace = residualTrace(level, saveable, outs.slice(1), 'replay')
        const lifted = inputs.map((x) => trace.lift(x))
        const { pullback } = vjpTransform(
          (xs: readonly Value[]) => f(...withInputs(lifted, wrt, xs)),
          wrt.map((i) => arg(lifted, i)),
        )
        trace.replaying = false
        return pick(pullback(g).map((c) => trace.unwrap(c)))
      })
    },
  })
  // A function that closes over a value being differentiated cannot be rematerialised from its inputs alone: the
  // captured value would be a second, hidden input. Then the call is made directly (the same value and derivatives, no
  // memory saved), which is also what happens when the captured value is a constant of every transform.
  return (...inputs) => {
    try {
      return arg(bind(primitive, inputs, null), 0)
    } catch (e) {
      if (isOmaiError(e, 'not-differentiable') && e.details['closedOver'] === primitive) return f(...inputs)
      throw e
    }
  }
}

/**
 * The straight-through estimator: the value of `f(x)` with the derivative of the identity, for functions whose own
 * derivative is zero or undefined almost everywhere (rounding, quantisation, choosing a discrete code). The result is
 * `x + stopGradient(f(x) - x)`, so it works in every mode and under `vmap`.
 *
 * @param f - A function whose output has the shape of its float input.
 * @returns The function with an identity derivative.
 * @concept straight-through-estimator
 * @example
 * ```ts
 * import { straightThrough, grad } from 'omai-engine/autodiff'
 * import { round, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const roundST = straightThrough(round)
 * toArray(roundST(tensor([0.4, 1.6]))) // => [0, 2]
 * toArray(grad((x: Value) => sum(roundST(x)))(tensor([0.4, 1.6]))) // => [1, 1]
 * ```
 */
export function straightThrough(f: (x: Value) => Value): (x: TensorLike) => Value {
  return (input) => {
    const x = asTensor(input)
    return add(x, stopGradientOp(sub(f(x), x)))
  }
}

let reversal: ((x: Value, lambda: Value) => Value) | undefined

/**
 * The gradient reversal layer of domain-adversarial training (Ganin and Lempitsky, 2015): the identity on the forward
 * pass and, on the backward pass, the incoming gradient times `-lambda`. Placed between a feature extractor and a domain
 * classifier it makes the extractor climb the domain loss that the classifier descends, in one gradient step and with no
 * second optimiser; `lambda` is a constant, and is usually ramped from 0 to 1 over training.
 *
 * @param x - The features.
 * @param lambda - The factor of the reversed gradient (default 1); a constant, it receives no gradient.
 * @returns `x`, with the reversed derivative.
 * @concept domain-adaptation
 * @index function Gradient reversal: identity forward, minus lambda times the gradient backward.
 * @example
 * ```ts
 * import { gradientReversal, grad } from 'omai-engine/autodiff'
 * import { square, sum, tensor, toArray, type Value } from 'omai-engine/tensor'
 * const loss = (x: Value): Value => sum(square(gradientReversal(x, 0.5)))
 * // The value is 1 + 4 = 5 and the gradient is -0.5 times 2 x.
 * toArray(grad(loss)(tensor([1, 2]))) // => [-1, -2]
 * ```
 */
export function gradientReversal(x: TensorLike, lambda = 1): Value {
  reversal ??= customVjp({
    name: 'gradientReversal',
    forward: (z) => z,
    vjp: (g, inputs) => [mul(g, neg(inputs[1] as Value)), null],
  })
  return reversal(asTensor(x) as Value, asTensor(lambda) as Value)
}
