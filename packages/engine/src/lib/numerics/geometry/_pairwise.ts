/**
 * Pairwise distances between traced points as one primitive, so that a gradient through `cdist`, `pdist` and
 * `pairwiseDistances` takes memory m n (and m d for the points) instead of the m n d of the broadcast composition, whose
 * difference tensor and its derivative intermediates are what a differentiated distance matrix used to allocate.
 *
 * The metrics with a closed form per pair are covered: euclidean, sqeuclidean, cityblock, chebyshev and minkowski
 * (order 1 or more, concrete weights), cosine, and correlation as the cosine of the centred rows. The forward pass is the
 * direct loop of `cdist` (`_rows.ts`), so the values are those of the broadcast bit for bit. The derivative of a distance
 * with respect to the coordinates of its two points is one small vector per pair; the rules fill it into a scratch array
 * and contract it with the cotangent (reverse) or the tangents (forward), in two more primitives, `pairwiseDistanceVjp` and
 * `pairwiseDistanceJvp`, so a first derivative never forms the m n d tensor. The subgradients are those of the operations:
 * zero where a distance is zero, the sign of a difference zero at zero, the maximum shared equally among ties.
 *
 * The derivatives of those two (second and higher order) are the derivatives of the same functions written with
 * operations on the broadcast, through `vjp` and `jvp` of `reference`, so they are right to every order by construction
 * and take the broadcast's memory. A gradient through this primitive agrees with the gradient through the broadcast to
 * rounding (the sums over the other points are added in another order), not bit for bit.
 */

import { jvp, vjp } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  type Aval,
  arg,
  type BatchResult,
  bind,
  bind1,
  definePrimitive,
  fromStorage,
  isTraced,
  mean,
  moveBatchAxis,
  type Primitive,
  reshape,
  sliceAxis,
  squeeze,
  stack,
  sub,
  type Tensor,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { concreteParameter, pairwiseRows, rowNorms } from './_rows.ts'
import type { DistanceMetric, MetricOptions } from './distances.ts'

/** The metrics the primitive covers. */
type PairwiseMetric = 'euclidean' | 'sqeuclidean' | 'cityblock' | 'chebyshev' | 'minkowski' | 'cosine'

const COVERED: ReadonlySet<string> = new Set<string>([
  'euclidean',
  'sqeuclidean',
  'cityblock',
  'chebyshev',
  'minkowski',
  'cosine',
  'correlation',
])

interface PairwiseParams {
  readonly metric: PairwiseMetric
  /** The Minkowski order (1 or more, finite); unused by the other metrics. */
  readonly p: number
  /** The per-coordinate weights of the weighted metrics, as given (concrete `[d]`). */
  readonly weights: MetricOptions['w']
  /** The same weights as numbers. */
  readonly w: Float64Array | undefined
  /** The distance matrix of `[m, d]` against `[n, d]` by operations on the broadcast: what the second derivatives differentiate. */
  readonly reference: (a: Value, b: Value) => Value
}

interface VjpParams extends PairwiseParams {
  readonly wantA: boolean
  readonly wantB: boolean
}

interface JvpParams extends PairwiseParams {
  readonly hasA: boolean
  readonly hasB: boolean
}

/**
 * For the pair of row `i` of x and row `j` of y: the derivative of the distance with respect to each coordinate of the
 * first point (`ca`) and of the second (`cb`), written into the scratch arrays; `false` when the distance has no
 * derivative there (all zero), where the contraction skips the pair. The arithmetic follows the forward loop's.
 */
function coefficientsOf(
  params: PairwiseParams,
  x: Float64Array,
  y: Float64Array,
  m: number,
  n: number,
  d: number,
): (i: number, j: number, ca: Float64Array, cb: Float64Array) => boolean {
  const { metric, p, w } = params
  const weight = (k: number): number => (w === undefined ? 1 : (w[k] as number))
  switch (metric) {
    case 'sqeuclidean':
      return (i, j, ca, cb) => {
        for (let k = 0; k < d; k++) {
          const c = 2 * ((x[i * d + k] as number) - (y[j * d + k] as number)) * weight(k)
          ca[k] = c
          cb[k] = -c
        }
        return true
      }
    case 'euclidean':
      // sqrt above zero: the derivative of the root is w (a - b) / sqrt(sum), and none where the sum is not positive.
      return (i, j, ca, cb) => {
        let s = 0
        for (let k = 0; k < d; k++) {
          const t = (x[i * d + k] as number) - (y[j * d + k] as number)
          s += t * t * weight(k)
        }
        if (s <= 0) return false
        const root = Math.sqrt(s)
        for (let k = 0; k < d; k++) {
          const c = (((x[i * d + k] as number) - (y[j * d + k] as number)) * weight(k)) / root
          ca[k] = c
          cb[k] = -c
        }
        return true
      }
    case 'cityblock':
      return (i, j, ca, cb) => {
        for (let k = 0; k < d; k++) {
          const c = Math.sign((x[i * d + k] as number) - (y[j * d + k] as number)) * weight(k)
          ca[k] = c
          cb[k] = -c
        }
        return true
      }
    case 'chebyshev': {
      // The maximum of w |a - b|: its derivative is shared equally among the coordinates that tie for it.
      const scaled = new Float64Array(d)
      return (i, j, ca, cb) => {
        let best = Number.NEGATIVE_INFINITY
        for (let k = 0; k < d; k++) {
          const u = Math.abs((x[i * d + k] as number) - (y[j * d + k] as number)) * weight(k)
          scaled[k] = u
          best = Math.max(best, u)
        }
        let ties = 0
        for (let k = 0; k < d; k++) if (scaled[k] === best) ties++
        for (let k = 0; k < d; k++) {
          // A NaN maximum equals nothing, so no coordinate shares it: 0 / 0, as the operations give.
          const share = ties === 0 ? Number.NaN : scaled[k] === best ? 1 / ties : 0
          const c = share * weight(k) * Math.sign((x[i * d + k] as number) - (y[j * d + k] as number))
          ca[k] = c
          cb[k] = -c
        }
        return true
      }
    }
    case 'minkowski':
      // (sum w |a - b|^p)^(1/p): w |a - b|^(p - 1) sign(a - b) sum^(1/p - 1), and none for a zero sum.
      return (i, j, ca, cb) => {
        let s = 0
        for (let k = 0; k < d; k++) {
          const q = Math.abs((x[i * d + k] as number) - (y[j * d + k] as number)) ** p
          s += w === undefined ? q : q * (w[k] as number)
        }
        if (s === 0) return false
        const scale = s ** (1 / p - 1)
        for (let k = 0; k < d; k++) {
          const t = (x[i * d + k] as number) - (y[j * d + k] as number)
          const c = weight(k) * Math.abs(t) ** (p - 1) * Math.sign(t) * scale
          ca[k] = c
          cb[k] = -c
        }
        return true
      }
    case 'cosine': {
      // 1 - a.b / (|a| |b|): the derivative is -(b - (a.b / |a|^2) a) / (|a| |b|) for a and the same with the roles swapped.
      const nx = rowNorms(x, m, d)
      const ny = rowNorms(y, n, d)
      return (i, j, ca, cb) => {
        const na = nx[i] as number
        const nb = ny[j] as number
        const norms = na * nb
        if (norms === 0) return false
        let dot = 0
        for (let k = 0; k < d; k++) dot += (x[i * d + k] as number) * (y[j * d + k] as number)
        const fa = dot / (na * na)
        const fb = dot / (nb * nb)
        for (let k = 0; k < d; k++) {
          ca[k] = -((y[j * d + k] as number) - fa * (x[i * d + k] as number)) / norms
          cb[k] = -((x[i * d + k] as number) - fb * (y[j * d + k] as number)) / norms
        }
        return true
      }
    }
  }
}

/** Both cotangents of the distance matrix `g` `[m, n]`: row i of the first point gets sum_j g_ij ca, row j of the second sum_i g_ij cb. */
function vjpKernel(params: VjpParams, a: Tensor, b: Tensor, g: Tensor): readonly Tensor[] {
  const m = a.shape[0] ?? 0
  const n = b.shape[0] ?? 0
  const d = a.shape[1] ?? 0
  const x = a.data as Float64Array
  const y = b.data as Float64Array
  const cot = g.data as Float64Array
  const da = new Float64Array(m * d)
  const db = new Float64Array(n * d)
  const ca = new Float64Array(d)
  const cb = new Float64Array(d)
  const coefficients = coefficientsOf(params, x, y, m, n, d)
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      if (!coefficients(i, j, ca, cb)) continue
      const gij = cot[i * n + j] as number
      if (params.wantA) for (let k = 0; k < d; k++) da[i * d + k] = (da[i * d + k] as number) + gij * (ca[k] as number)
      if (params.wantB) for (let k = 0; k < d; k++) db[j * d + k] = (db[j * d + k] as number) + gij * (cb[k] as number)
    }
  return [fromStorage(da, [m, d], 'float64'), fromStorage(db, [n, d], 'float64')]
}

/** The tangent of the distance matrix along `ta` (first points) and `tb` (second points): sum_k ca ta_ik + cb tb_jk per pair. */
function jvpKernel(params: JvpParams, a: Tensor, b: Tensor, ta: Tensor | undefined, tb: Tensor | undefined): Tensor {
  const m = a.shape[0] ?? 0
  const n = b.shape[0] ?? 0
  const d = a.shape[1] ?? 0
  const x = a.data as Float64Array
  const y = b.data as Float64Array
  const tx = ta === undefined ? undefined : (ta.data as Float64Array)
  const ty = tb === undefined ? undefined : (tb.data as Float64Array)
  const out = new Float64Array(m * n)
  const ca = new Float64Array(d)
  const cb = new Float64Array(d)
  const coefficients = coefficientsOf(params, x, y, m, n, d)
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      if (!coefficients(i, j, ca, cb)) continue
      let s = 0
      if (tx !== undefined) for (let k = 0; k < d; k++) s += (ca[k] as number) * (tx[i * d + k] as number)
      if (ty !== undefined) for (let k = 0; k < d; k++) s += (cb[k] as number) * (ty[j * d + k] as number)
      out[i * n + j] = s
    }
  return fromStorage(out, [m, n], 'float64')
}

/**
 * The jvp and vjp rules of a primitive whose function is also written with operations (`f`): the derivatives of the
 * operations form, by `jvp` and `vjp` of it. They are differentiable to every order, as the operations are.
 */
function rulesByOperations<P>(
  f: (inputs: readonly Value[], params: P) => readonly Value[],
): Pick<Primitive<P>, 'jvp' | 'vjp'> {
  return {
    jvp: (primals, tangents, params) => {
      const filled = primals.map((x, i) => tangents[i] ?? zeros(x.shape, { dtype: x.dtype }))
      return jvp((xs: readonly Value[]) => f(xs, params), primals, filled).tangent
    },
    vjp: (cotangents, inputs, params) => {
      const { out, pullback } = vjp((xs: readonly Value[]) => f(xs, params), inputs)
      return pullback(out.map((o, i) => cotangents[i] ?? zeros(o.shape, { dtype: o.dtype })))
    },
  }
}

const pairAval = (a: Aval, b: Aval): Aval => ({ shape: [a.shape[0] ?? 0, b.shape[0] ?? 0], dtype: 'float64' })

// The cotangents of the points by operations: the pullback of the broadcast distances, zeros for a side that is not wanted.
function vjpByOperations([g, a, b]: readonly Value[], params: VjpParams): readonly Value[] {
  const { pullback } = vjp((xs: readonly Value[]) => params.reference(arg(xs, 0), arg(xs, 1)), [a as Value, b as Value])
  const [da, db] = pullback(g as Value)
  return [
    params.wantA ? (da as Value) : zeros((a as Value).shape, { dtype: 'float64' }),
    params.wantB ? (db as Value) : zeros((b as Value).shape, { dtype: 'float64' }),
  ]
}

// The tangent of the distance matrix by operations: the jvp of the broadcast distances along the tangents given.
function jvpByOperations(inputs: readonly Value[], params: JvpParams): readonly Value[] {
  const [a, b] = inputs as [Value, Value]
  let next = 2
  const ta = params.hasA ? (inputs[next++] as Value) : zeros(a.shape, { dtype: 'float64' })
  const tb = params.hasB ? (inputs[next++] as Value) : zeros(b.shape, { dtype: 'float64' })
  const { tangent } = jvp((xs: readonly Value[]) => params.reference(arg(xs, 0), arg(xs, 1)), [a, b], [ta, tb])
  return [tangent]
}

const vjpPrimitive: Primitive<VjpParams> = definePrimitive<VjpParams>({
  name: 'pairwiseDistanceVjp',
  abstractEval: ([, a, b]) => [
    { shape: [...(a as Aval).shape], dtype: 'float64' },
    { shape: [...(b as Aval).shape], dtype: 'float64' },
  ],
  impl: ([g, a, b], params) => vjpKernel(params, a as Tensor, b as Tensor, g as Tensor),
  ...rulesByOperations<VjpParams>(vjpByOperations),
  describe: ({ metric }) => metric,
})

const jvpPrimitive: Primitive<JvpParams> = definePrimitive<JvpParams>({
  name: 'pairwiseDistanceJvp',
  abstractEval: ([a, b]) => [pairAval(a as Aval, b as Aval)],
  impl: ([a, b, ...tangents], params) => {
    const ta = params.hasA ? tangents[0] : undefined
    const tb = params.hasB ? tangents[params.hasA ? 1 : 0] : undefined
    return [jvpKernel(params, a as Tensor, b as Tensor, ta, tb)]
  },
  ...rulesByOperations<JvpParams>(jvpByOperations),
  describe: ({ metric }) => metric,
})

const distancePrimitive: Primitive<PairwiseParams> = definePrimitive<PairwiseParams>({
  name: 'pairwiseDistance',
  abstractEval: ([a, b]) => [pairAval(a as Aval, b as Aval)],
  impl: ([a, b], params) => {
    const options: MetricOptions = {
      ...(params.metric === 'minkowski' ? { p: params.p } : {}),
      ...(params.weights === undefined ? {} : { w: params.weights }),
    }
    const out = pairwiseRows(a as Tensor, b as Tensor, params.metric, options)
    if (out === undefined) throw new OmaiError('value', `pairwiseDistance: the ${params.metric} loop does not apply`)
    return [out]
  },
  jvp: ([a, b], [ta, tb], params) => {
    const first = ta ?? null
    const second = tb ?? null
    if (first === null && second === null) return [null]
    const inputs = [a as Value, b as Value, ...(first === null ? [] : [first]), ...(second === null ? [] : [second])]
    return [bind1(jvpPrimitive, inputs, { ...params, hasA: first !== null, hasB: second !== null })]
  },
  vjp: ([g], [a, b], params, _outputs, needs) => {
    if (g === null || g === undefined) return [null, null]
    const wantA = needs?.[0] ?? true
    const wantB = needs?.[1] ?? true
    if (!wantA && !wantB) return [null, null]
    const [da, db] = bind(vjpPrimitive, [g, a as Value, b as Value], { ...params, wantA, wantB })
    return [wantA ? (da as Value) : null, wantB ? (db as Value) : null]
  },
  // One batched operand folds into the rows of the loop (its batch and its rows are one stack of rows, the other
  // operand is read for each); both batched go one example at a time.
  batch: ([a, b], dims, params, size): BatchResult => {
    const da = dims[0] ?? null
    const db = dims[1] ?? null
    if (da !== null && db !== null) {
      const xs = moveBatchAxis(a as Value, da, 0, size)
      const ys = moveBatchAxis(b as Value, db, 0, size)
      const one = (v: Value, e: number): Value => squeeze(sliceAxis(v, 0, e, e + 1), 0)
      const examples = Array.from({ length: size }, (_, e) =>
        bind1(distancePrimitive, [one(xs, e), one(ys, e)], params),
      )
      return { outputs: [stack(examples, 0)], dims: [0] }
    }
    if (da !== null) {
      // [size, m, d] and [n, d]: one stack of size m rows against the n rows.
      const xs = moveBatchAxis(a as Value, da, 0, size)
      const [, m = 0, d = 0] = xs.shape
      const out = bind1(distancePrimitive, [reshape(xs, [size * m, d]), b as Value], params)
      return { outputs: [reshape(out, [size, m, (b as Value).shape[0] ?? 0])], dims: [0] }
    }
    // [m, d] and [size, n, d]: the m rows against one stack of size n rows.
    const ys = moveBatchAxis(b as Value, db as number, 0, size)
    const [, n = 0, d = 0] = ys.shape
    const out = bind1(distancePrimitive, [a as Value, reshape(ys, [size * n, d])], params)
    return { outputs: [reshape(out, [(a as Value).shape[0] ?? 0, size, n])], dims: [1] }
  },
  describe: ({ metric }) => metric,
})

/**
 * The distance matrix between the rows of two traced point sets by the primitive, or `undefined` when it does not apply
 * and the broadcast computes it: concrete points (the direct loop serves them), a metric the primitive does not cover,
 * traced or mis-shaped weights, a dtype other than float64, an empty axis, or a Minkowski order below 1.
 *
 * @param a - Points `[m, d]`.
 * @param b - Points `[n, d]`.
 * @param metric - The metric.
 * @param options - Its options as `cdist` resolved them.
 * @param broadcast - The distance matrix by operations on the broadcast, for a metric and the same options.
 * @returns The distances `[m, n]`, or `undefined`.
 */
export function tracedPairwise(
  a: Value,
  b: Value,
  metric: DistanceMetric,
  options: MetricOptions,
  broadcast: (a: Value, b: Value, metric: DistanceMetric) => Value,
): Value | undefined {
  if (!isTraced(a) && !isTraced(b)) return undefined
  if (a.dtype !== 'float64' || b.dtype !== 'float64' || !COVERED.has(metric)) return undefined
  const d = a.shape[1] ?? 0
  if ((a.shape[0] ?? 0) === 0 || (b.shape[0] ?? 0) === 0 || d === 0) return undefined
  const kind: PairwiseMetric = metric === 'correlation' ? 'cosine' : (metric as PairwiseMetric)
  const weighted = kind !== 'cosine'
  const w = weighted && options.w !== undefined ? concreteParameter(options.w, [d]) : undefined
  if (weighted && options.w !== undefined && w === undefined) return undefined
  const p = kind === 'minkowski' ? (options.p ?? 2) : 2
  if (kind === 'minkowski' && !(Number.isFinite(p) && p >= 1)) return undefined
  const params: PairwiseParams = {
    metric: kind,
    p,
    weights: weighted ? options.w : undefined,
    w,
    reference: (x, y) => broadcast(x, y, kind),
  }
  const rows = (x: Value): Value => (metric === 'correlation' ? sub(x, mean(x, -1, true)) : x)
  return bind1(distancePrimitive, [rows(a), rows(b)], params)
}
