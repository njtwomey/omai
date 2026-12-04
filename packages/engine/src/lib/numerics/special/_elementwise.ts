import {
  abs,
  add,
  allocate,
  arg,
  batchElementwise,
  bind,
  bind1,
  broadcastShapes,
  definePrimitive,
  div,
  type FloatDType,
  type MaybeZero,
  maximum,
  mul,
  type Primitive,
  promoteFloat,
  sizeOf,
  sub,
  sumToShape,
  type Tensor,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'

/** d out / d (one argument), written with operations so that it is itself differentiable. */
export type Partial = (xs: readonly Value[], out: Value) => Value

/**
 * The partial derivatives of a function whose partials share work, asked for together: `needs[i]` says whether the
 * partial in argument i is wanted. Return `null` for the others, without computing them.
 */
export type Partials = (xs: readonly Value[], out: Value, needs: readonly boolean[]) => readonly MaybeZero[]

function broadcastAll(xs: readonly Tensor[]): { shape: number[]; full: Tensor[] } {
  const first = xs[0] as Tensor
  const shape = xs.reduce<number[]>((s, x) => broadcastShapes(s, x.shape), [])
  return { shape, full: xs.map((x) => first.backend.broadcastTo(x, shape)) }
}

function evaluate(kernel: (...args: number[]) => number, xs: readonly Tensor[]): Tensor {
  const first = xs[0] as Tensor
  const dtype = first.dtype as FloatDType
  if (xs.length === 1) return first.backend.map(first, kernel, dtype)
  if (xs.length === 2) return first.backend.map2(first, xs[1] as Tensor, kernel, dtype)
  const { shape, full } = broadcastAll(xs)
  const out = allocate(dtype, sizeOf(shape))
  const args = new Array<number>(xs.length)
  for (let i = 0; i < out.length; i++) {
    for (let j = 0; j < full.length; j++) args[j] = (full[j] as Tensor).data[i] ?? 0
    out[i] = kernel(...args)
  }
  return first.backend.wrap(dtype, shape, out)
}

/** A central finite difference in argument `i` of a function applied with `apply`: step `1e-6 max(1, |x|)`. */
function differences(apply: (xs: readonly Value[]) => readonly Value[], xs: readonly Value[], i: number): Value[] {
  const x = xs[i] as Value
  const h = mul(maximum(abs(x), 1), 1e-6)
  const up = apply(xs.map((v, j) => (j === i ? add(v, h) : v)))
  const down = apply(xs.map((v, j) => (j === i ? sub(v, h) : v)))
  return up.map((u, k) => div(sub(u, down[k] as Value), mul(h, 2)))
}

/**
 * An elementwise special function of any number of broadcast arguments as a primitive. Each argument has a partial
 * derivative written with operations, or `null` for a central finite difference of the function itself (step
 * `1e-6 max(1, |x|)`, relative accuracy about 1e-8 to 1e-10). A finite-difference partial is used only where no
 * convenient closed form exists (derivatives with respect to orders, degrees of freedom of some inverses, and second
 * derivatives of derivative kernels); each such case is stated in the function's documentation. A function whose
 * partials share work gives them all at once instead (`Partials`). Either way only the partials of the arguments a
 * derivative is taken in are computed: reverse mode passes which inputs need a cotangent, forward mode which carry a
 * tangent.
 */
export function special(
  name: string,
  kernel: (...args: number[]) => number,
  partials: readonly (Partial | null)[] | Partials,
): (...xs: TensorLike[]) => Value {
  const apply = (xs: readonly Value[]): Value => bind1(primitive, xs, null)
  const joint = typeof partials === 'function' ? partials : null
  const rules: readonly Partial[] =
    typeof partials === 'function'
      ? []
      : partials.map((p, i) => p ?? ((xs) => differences((v) => [apply(v)], xs, i)[0] as Value))
  const partial = (ps: readonly MaybeZero[] | null, xs: readonly Value[], out: Value, i: number): Value =>
    ps === null ? (rules[i] as Partial)(xs, out) : (ps[i] as Value)
  const primitive: Primitive<null> = definePrimitive<null>({
    name,
    abstractEval: (xs) => [
      { shape: xs.reduce<number[]>((s, x) => broadcastShapes(s, x.shape), []), dtype: arg(xs, 0).dtype },
    ],
    impl: (xs) => [evaluate(kernel, xs)],
    jvp: (xs, ts, _p, outs) => {
      const out = arg(outs, 0)
      const ps =
        joint === null
          ? null
          : joint(
              xs,
              out,
              ts.map((t) => t !== null),
            )
      let total: MaybeZero = null
      ts.forEach((t, i) => {
        if (t === null) return
        const term = mul(t, partial(ps, xs, out, i))
        total = total === null ? term : add(total, term)
      })
      return [total]
    },
    vjp: (gs, xs, _p, outs, needs) => {
      const g = arg(gs, 0)
      if (g === null) return xs.map(() => null)
      const out = arg(outs, 0)
      const wanted = xs.map((_, i) => needs?.[i] !== false)
      const ps = joint === null ? null : joint(xs, out, wanted)
      return xs.map((x, i) => (wanted[i] === true ? sumToShape(mul(g, partial(ps, xs, out, i)), x.shape) : null))
    },
    batch: (xs, ds) => batchElementwise(primitive, xs, ds, null),
  })
  return (...xs) => apply(promoteFloat(...xs))
}

/**
 * Two elementwise functions that come out of one computation (the shape derivatives of the incomplete beta function
 * share their continued fraction) as one primitive with two outputs, for callers that need both. Their own derivatives
 * are central finite differences of the pair, as `special` takes them for a `null` partial, so each output
 * differentiates to the same values as a primitive of its own.
 */
export function specialPair(
  name: string,
  kernel: (...args: number[]) => readonly [number, number],
): (...xs: TensorLike[]) => readonly [Value, Value] {
  const apply = (xs: readonly Value[]): readonly Value[] => bind(primitive, xs, null)
  const primitive: Primitive<null> = definePrimitive<null>({
    name,
    abstractEval: (xs) => {
      const aval = { shape: xs.reduce<number[]>((s, x) => broadcastShapes(s, x.shape), []), dtype: arg(xs, 0).dtype }
      return [aval, aval]
    },
    impl: (xs) => {
      const first = xs[0] as Tensor
      const dtype = first.dtype as FloatDType
      const { shape, full } = broadcastAll(xs)
      const n = sizeOf(shape)
      const out0 = allocate(dtype, n)
      const out1 = allocate(dtype, n)
      const args = new Array<number>(xs.length)
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < full.length; j++) args[j] = (full[j] as Tensor).data[i] ?? 0
        const [v0, v1] = kernel(...args)
        out0[i] = v0
        out1[i] = v1
      }
      return [first.backend.wrap(dtype, shape, out0), first.backend.wrap(dtype, shape, out1)]
    },
    jvp: (xs, ts) => {
      let t0: MaybeZero = null
      let t1: MaybeZero = null
      ts.forEach((t, i) => {
        if (t === null) return
        const [d0, d1] = differences(apply, xs, i) as [Value, Value]
        const u0 = mul(t, d0)
        const u1 = mul(t, d1)
        t0 = t0 === null ? u0 : add(t0, u0)
        t1 = t1 === null ? u1 : add(t1, u1)
      })
      return [t0, t1]
    },
    vjp: (gs, xs, _p, _outs, needs) => {
      const g0 = gs[0] ?? null
      const g1 = gs[1] ?? null
      if (g0 === null && g1 === null) return xs.map(() => null)
      return xs.map((x, i) => {
        if (needs?.[i] === false) return null
        const [d0, d1] = differences(apply, xs, i) as [Value, Value]
        if (g1 === null) return sumToShape(mul(g0 as Value, d0), x.shape)
        if (g0 === null) return sumToShape(mul(g1, d1), x.shape)
        return add(sumToShape(mul(g0, d0), x.shape), sumToShape(mul(g1, d1), x.shape))
      })
    },
    batch: (xs, ds) => batchElementwise(primitive, xs, ds, null),
  })
  return (...xs) => {
    const [v0, v1] = apply(promoteFloat(...xs))
    return [v0 as Value, v1 as Value]
  }
}
