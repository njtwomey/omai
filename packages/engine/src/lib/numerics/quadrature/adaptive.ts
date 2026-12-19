/**
 * Adaptive quadrature of a function on an interval: globally adaptive Gauss-Kronrod (QUADPACK's qag, the core of
 * `scipy.integrate.quad`), which keeps bisecting the subinterval with the largest error estimate, adaptive Simpson with
 * Richardson correction, and tanh-sinh (double-exponential) quadrature, which copes with endpoint singularities.
 * Subintervals are reported for figures. The Gauss-Kronrod quadrature is also a steppable algorithm (`quadAlgorithm`):
 * one step bisects the interval with the largest error.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  div,
  fromStorage,
  isfinite,
  item,
  mul,
  neg,
  primalOf,
  promoteFloat,
  sub,
  sum,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channels,
  defineContract,
  type RunStatus,
  runAlgorithm,
  scalar,
  type TraceTarget,
  tensor,
  traceGrid,
  withContract,
} from '../../trace/index.ts'
import { endOf, type TraceOptions, tracingOf } from '../_trace.ts'

// Gauss-Kronrod 7-15 nodes (non-negative half) and weights (QUADPACK qk15).
const XGK = [
  0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993945, 0.5860872354676911,
  0.4058451513773972, 0.20778495500789848, 0,
]
const WGK = [
  0.022935322010529224, 0.06309209262997856, 0.10479001032225019, 0.14065325971552592, 0.1690047266392679,
  0.19035057806478542, 0.20443294007529889, 0.20948214108472782,
]
const WG = [0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694]

const K15_NODES: readonly number[] = [...XGK.slice(0, 7).map((x) => -x), 0, ...XGK.slice(0, 7).reverse()]
const K15_WEIGHTS: readonly number[] = [...WGK.slice(0, 7), WGK[7] ?? 0, ...WGK.slice(0, 7).reverse()]
// The 7-point Gauss rule uses every other Kronrod node (odd indices in XGK order 1, 3, 5, and the centre).
const G7_WEIGHTS: readonly number[] = K15_NODES.map((_, i) => {
  const k = i < 7 ? i : i === 7 ? 7 : 14 - i
  if (k === 7) return WG[3] ?? 0
  return k % 2 === 1 ? (WG[(k - 1) / 2] ?? 0) : 0
})

/**
 * Whether the nodes of the Kronrod rule on [l, r] have rounded onto an end point or onto each other: the interval is at the
 * roundoff floor, and bisecting it further (or evaluating the integrand there) has no meaning.
 */
function collapsed(l: number, r: number): boolean {
  const half = (r - l) / 2
  const mid = (l + r) / 2
  return K15_NODES.some((x) => !(mid + half * x > l && mid + half * x < r))
}

/** One subinterval of an adaptive quadrature, for figures. */
export interface QuadInterval {
  readonly a: number
  readonly b: number
  readonly estimate: number
  readonly error: number
}

/** Result of {@link quad}. */
export interface QuadResult {
  /** The integral, differentiable in the integrand's parameters. */
  readonly value: Value
  /** The estimated absolute error. */
  readonly error: number
  readonly intervals: readonly QuadInterval[]
  readonly evaluations: number
  readonly converged: boolean
  /**
   * `converged`; `completed` when the subinterval limit was reached, or when bisecting made no progress (a subinterval
   * is down to the roundoff floor, as next to an integrable singularity at a tolerance below what the rule can resolve
   * there): the run's reason says which.
   */
  readonly status: RunStatus
}

/** Options of {@link quad}. */
export interface QuadOptions {
  readonly epsabs?: number
  readonly epsrel?: number
  /** The maximum number of subintervals (default 50, as scipy). */
  readonly limit?: number
  /**
   * Points inside (a, b) where the integrand is irregular: the initial subdivision. A peak narrower than the node spacing of
   * the first interval (15 nodes) can be missed entirely (QUADPACK has the same weakness): put such a feature's position here.
   */
  readonly points?: readonly number[]
}

/** f on [0, 1] after the substitution for infinite limits (QUADPACK qagi): returns the transformed integrand. */
function transform(f: (x: Value) => Value, a: number, b: number): { g: (t: Value) => Value; lo: number; hi: number } {
  if (Number.isFinite(a) && Number.isFinite(b)) return { g: f, lo: a, hi: b }
  if (Number.isFinite(a)) {
    // x = a + (1 - t) / t on (0, 1], dx = dt / t^2.
    return { g: (t) => div(f(add(a, div(sub(1, t), t))), mul(t, t)), lo: 0, hi: 1 }
  }
  if (Number.isFinite(b)) return { g: (t) => div(f(sub(b, div(sub(1, t), t))), mul(t, t)), lo: 0, hi: 1 }
  // Both infinite: f(x) + f(-x) on [0, inf).
  return { g: (t) => div(add(f(div(sub(1, t), t)), f(neg(div(sub(1, t), t)))), mul(t, t)), lo: 0, hi: 1 }
}

/** The state of {@link quadAlgorithm}: the subintervals with their estimates and errors, and where the run stands. */
export interface QuadState {
  /** The subintervals in order of position, each with its Kronrod estimate and its error estimate. */
  readonly intervals: readonly QuadInterval[]
  /** The sum of the estimates. */
  readonly estimate: number
  /** The sum of the error estimates. */
  readonly error: number
  /** Integrand evaluations so far (15 per rule application). */
  readonly evaluations: number
  readonly converged: boolean
  /** The subinterval bisected by the last step (`null` before the first), and whether bisecting stopped making progress. */
  readonly split: readonly [number, number] | null
  readonly stalled: boolean
}

/** The paths {@link quadAlgorithm} logs, as a type. */
export type QuadPath =
  | 'quad/estimate'
  | 'quad/error'
  | 'quad/intervals'
  | 'quad/split'
  | 'quad/count'
  | 'quad/evaluations'

/**
 * What {@link quadAlgorithm} logs, by path: the integral and the error estimate so far, the subintervals (a row of
 * left end, right end, estimate and error for each), the interval just bisected, their number and the evaluations so far.
 */
export const quadContract: Contract<QuadState, QuadPath> = defineContract({
  'quad/estimate': scalar({ description: 'the integral estimate so far' }),
  'quad/error': scalar({ description: 'the sum of the subintervals’ error estimates', direction: 'lower' }),
  'quad/intervals': tensor({
    role: 'state',
    shape: ['entries'],
    description: 'the subintervals, flat, four numbers each: left end, right end, estimate, error',
  }),
  'quad/split': tensor({ role: 'output', shape: [2], description: 'the subinterval bisected in this step' }),
  'quad/count': scalar({ description: 'the number of subintervals' }),
  'quad/evaluations': scalar({ description: 'integrand evaluations so far' }),
})

/** A {@link quadAlgorithm}, with the integral of a state as a value that is differentiable in what the integrand closes over. */
export interface QuadAlgorithm extends Algorithm<QuadState, QuadPath> {
  /** The integral of a state: the Kronrod sums of its subintervals, assembled from traced evaluations. */
  value(state: QuadState): Value
}

/**
 * Globally adaptive Gauss-Kronrod quadrature (QUADPACK's qag with the 7-15 pair, the core of scipy.integrate.quad) as a
 * steppable algorithm. `init` applies the rule to the interval (or to the pieces cut at `points`); one step bisects the
 * subinterval with the largest error estimate and applies the rule to its halves; the run is converged when the total
 * error is below max(epsabs, epsrel |I|) and stops at the subinterval limit. Infinite limits are mapped to [0, 1].
 * The state is numbers only; `value(state)` assembles the integral from traced evaluations (the integrand is
 * evaluated at most once per subinterval, and a resumed run evaluates it again for the subintervals it lacks).
 *
 * @param f - The integrand, vectorised over a 1-D value of points.
 * @param a - Lower limit (may be -Infinity).
 * @param b - Upper limit (may be Infinity), greater than `a`.
 * @param options - Tolerances (default 1.49e-8), subinterval limit and breakpoints.
 * @returns The algorithm, with `value(state)` for the integral.
 * @throws OmaiError with code `value` unless a < b.
 * @concept quadrature
 * @example
 * ```ts
 * import { quadAlgorithm } from 'omai-engine/numerics/quadrature'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { sqrt } from 'omai-engine/tensor'
 * const s = runAlgorithm(quadAlgorithm((x) => sqrt(x), 0, 1), { maxSteps: 50 }).state
 * [s.intervals.length, s.converged] // => [11, true]
 * ```
 */
export function quadAlgorithm(f: (x: Value) => Value, a: number, b: number, options: QuadOptions = {}): QuadAlgorithm {
  if (!(a < b)) throw new OmaiError('value', 'quadAlgorithm: the lower limit must be below the upper limit')
  const { g, lo, hi } = transform(f, a, b)
  const epsabs = options.epsabs ?? 1.49e-8
  const epsrel = options.epsrel ?? 1.49e-8
  const limit = options.limit ?? 50
  const memo = new Map<string, { value: Value; estimate: number; error: number }>()
  const rule = (l: number, r: number): { value: Value; estimate: number; error: number } => {
    const hit = memo.get(`${l}|${r}`)
    if (hit !== undefined) return hit
    const half = (r - l) / 2
    const mid = (l + r) / 2
    const xs = K15_NODES.map((x) => mid + half * x)
    const raw = g(fromStorage(Float64Array.from(xs), [15], 'float64'))
    // At the roundoff floor of an interval next to an integrable singularity a node lands on the singular point itself,
    // where the integrand is Infinity: such a value is dropped (the interval's weight is then below what can be resolved)
    // instead of making the whole integral Infinity.
    const fx = collapsed(l, r) ? where(isfinite(raw), raw, 0) : raw
    const kronrod = mul(sum(mul(fx, fromStorage(Float64Array.from(K15_WEIGHTS), [15], 'float64'))), half)
    const values = toFlat(primalOf(fx))
    const gauss = half * values.reduce((s, v, i) => s + v * (G7_WEIGHTS[i] ?? 0), 0)
    const estimate = item(primalOf(kronrod))
    const made = { value: kronrod, estimate, error: Math.abs(estimate - gauss) }
    memo.set(`${l}|${r}`, made)
    return made
  }
  const piece = (l: number, r: number): QuadInterval => {
    const { estimate, error } = rule(l, r)
    return { a: l, b: r, estimate, error }
  }
  const summarise = (
    intervals: readonly QuadInterval[],
    evaluations: number,
    split: readonly [number, number] | null,
    stalled: boolean,
  ): QuadState => {
    const estimate = intervals.reduce((s, iv) => s + iv.estimate, 0)
    const error = intervals.reduce((s, iv) => s + iv.error, 0)
    return {
      intervals,
      estimate,
      error,
      evaluations,
      converged: error <= Math.max(epsabs, epsrel * Math.abs(estimate)),
      split,
      stalled,
    }
  }
  return {
    name: 'quad',
    config: { a, b, epsabs, epsrel, limit, points: [...(options.points ?? [])] },
    schema: withContract(channels({}), quadContract),
    init: () => {
      const cuts = [lo, ...(options.points ?? []).filter((p) => p > lo && p < hi).sort((x, y) => x - y), hi]
      const intervals = cuts.slice(0, -1).map((l, i) => piece(l, cuts[i + 1] as number))
      return summarise(intervals, 15 * intervals.length, null, false)
    },
    step: (s, ctx) => {
      let worst = 0
      s.intervals.forEach((iv, i) => {
        if (iv.error > (s.intervals[worst]?.error ?? 0)) worst = i
      })
      const iv = s.intervals[worst] as QuadInterval
      const mid = (iv.a + iv.b) / 2
      const next =
        mid <= iv.a || mid >= iv.b || collapsed(iv.a, iv.b)
          ? summarise(s.intervals, s.evaluations, [iv.a, iv.b], true)
          : summarise(
              [...s.intervals.slice(0, worst), piece(iv.a, mid), piece(mid, iv.b), ...s.intervals.slice(worst + 1)],
              s.evaluations + 30,
              [iv.a, iv.b],
              false,
            )
      if (ctx.wants('quad/estimate')) ctx.log('quad/estimate', next.estimate)
      if (ctx.wants('quad/error')) ctx.log('quad/error', next.error)
      if (ctx.wants('quad/intervals'))
        ctx.log('quad/intervals', Float64Array.from(next.intervals.flatMap((v) => [v.a, v.b, v.estimate, v.error])))
      if (ctx.wants('quad/split')) ctx.log('quad/split', Float64Array.from([iv.a, iv.b]))
      if (ctx.wants('quad/count')) ctx.log('quad/count', next.intervals.length)
      if (ctx.wants('quad/evaluations')) ctx.log('quad/evaluations', next.evaluations)
      return next
    },
    // A sum that is not finite is reported once the run ends: bisecting can move the nodes off a singular point.
    done: (s): RunStatus | undefined => {
      if (s.converged) return 'converged'
      if (!s.stalled && s.intervals.length < limit) return undefined
      if (!Number.isFinite(s.estimate)) return 'diverged'
      // A subinterval that cannot be split is the method's own stall: completed, with the reason (the end-status rule).
      return 'completed'
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'the integral estimate is not finite'
      if (status === 'completed' && s.stalled) return 'the worst subinterval cannot be split any further'
      return status === 'completed' ? `maximum number of subintervals (${limit}) reached` : undefined
    },
    value: (s) => s.intervals.map((iv) => rule(iv.a, iv.b).value).reduce((x, y) => add(x, y)),
  }
}

/**
 * Globally adaptive Gauss-Kronrod quadrature (QUADPACK's qag with the 7-15 pair, the core of scipy.integrate.quad):
 * repeatedly bisect the interval with the largest error estimate until the total error is below max(epsabs, epsrel
 * |I|). Infinite limits are mapped to [0, 1]. Intervals are chosen on concrete values; the returned value is assembled
 * from traced evaluations, so it is differentiable in anything the integrand closes over. {@link quadAlgorithm} run
 * to its end.
 *
 * @param f - The integrand, vectorised over a 1-D value of points.
 * @param a - Lower limit (may be -Infinity).
 * @param b - Upper limit (may be Infinity).
 * @param options - Tolerances (default 1.49e-8), subinterval limit and breakpoints.
 *   With `tracer` and `policy` (or a `parent` run) the run is recorded.
 * @returns The value, error estimate and the intervals used.
 * @concept quadrature
 * @index function Adaptive Gauss-Kronrod integration, like scipy.integrate.quad.
 * @example
 * ```ts
 * import { quad } from 'omai-engine/numerics/quadrature'
 * import { exp, item, neg, square } from 'omai-engine/tensor'
 * Math.abs(item(quad((x) => exp(neg(square(x))), -Infinity, Infinity).value) - Math.sqrt(Math.PI)) < 1e-10 // => true
 * ```
 */
export function quad(
  f: (x: Value) => Value,
  a: number,
  b: number,
  options: QuadOptions & TraceOptions = {},
): QuadResult {
  if (a === b)
    return {
      value: mul(f(promoteFloat([a])[0] as Value), 0) as Value,
      error: 0,
      intervals: [],
      evaluations: 0,
      converged: true,
      status: 'converged',
    }
  if (a > b) {
    const r = quad(f, b, a, options)
    return { ...r, value: neg(r.value) }
  }
  const algorithm = quadAlgorithm(f, a, b, options)
  const run = runAlgorithm(algorithm, { ...tracingOf(options), maxSteps: options.limit ?? 50 })
  const s = run.state
  return {
    value: algorithm.value(s),
    error: s.error,
    intervals: s.intervals,
    evaluations: s.evaluations,
    converged: s.converged,
    status: run.status,
  }
}

/** The evaluations after which `adaptiveSimpson` stops subdividing (as `limit` bounds `quad`): about a second of work. */
const SIMPSON_EVALUATION_CAP = 1_000_000

/**
 * Adaptive Simpson quadrature with Richardson correction (Lyness): recursively halve intervals whose two-panel and
 * one-panel Simpson estimates disagree by more than 15 tol. A panel that is still not resolved after
 * 1,000,000 evaluations in all is accepted as it stands, as one at the maximum depth is, so the
 * routine always returns; compare `evaluations` with 1,000,000 to see that it did.
 *
 * @param f - The integrand (vectorised over a 1-D value).
 * @param a - Lower limit.
 * @param b - Upper limit.
 * @param options - Tolerance (default 1e-10) and maximum depth (default 50); `tracer`, `policy` and `parent` record the
 * result.
 * @returns The estimate and the number of evaluations; `converged` is false (status `completed`) when some panel was
 *   accepted at the depth limit or the evaluation cap without meeting the tolerance.
 * @throws OmaiError with code `value` when a limit is not finite or the integrand is not finite at a point it is
 * evaluated at (a NaN or an infinity anywhere would otherwise refine every panel down to the depth limit).
 * @example
 * ```ts
 * import { adaptiveSimpson } from 'omai-engine/numerics/quadrature'
 * import { sin } from 'omai-engine/tensor'
 * Math.abs(adaptiveSimpson((x) => sin(x), 0, Math.PI).value - 2) < 1e-9 // => true
 * ```
 */
export function adaptiveSimpson(
  f: (x: Value) => Value,
  a: number,
  b: number,
  options: { readonly tol?: number; readonly maxDepth?: number } & TraceTarget = {},
): { readonly value: number; readonly evaluations: number; readonly converged: boolean; readonly status: RunStatus } {
  // The recursion has no iterations to record: the tape gets the result as one step.
  return traceGrid(
    'adaptive-simpson',
    options,
    {
      estimate: { description: 'the integral' },
      evaluations: { description: 'evaluations of the integrand' },
    },
    () => simpson(f, a, b, options),
    (r) => ({ estimate: [r.value], evaluations: [r.evaluations] }),
    (r) => endOf(r.value, r.converged, 'every panel met the tolerance', 'a panel was accepted at the depth limit'),
  )
}

/** The recursion itself, without the tape. */
function simpson(
  f: (x: Value) => Value,
  a: number,
  b: number,
  options: { readonly tol?: number; readonly maxDepth?: number },
): { readonly value: number; readonly evaluations: number; readonly converged: boolean; readonly status: RunStatus } {
  if (!Number.isFinite(a) || !Number.isFinite(b))
    throw new OmaiError('value', 'adaptiveSimpson: the limits must be finite')
  let evaluations = 0
  let resolved = true
  const at = (x: number): number => {
    evaluations += 1
    const fx = toFlat(primalOf(f(promoteFloat([x])[0] as Value)))[0] ?? Number.NaN
    if (!Number.isFinite(fx)) throw new OmaiError('value', `adaptiveSimpson: the integrand is not finite at ${x}`)
    return fx
  }
  const simpsonPanel = (l: number, r: number, fl: number, fm: number, fr: number): number =>
    ((r - l) / 6) * (fl + 4 * fm + fr)
  const recurse = (
    l: number,
    r: number,
    fl: number,
    fm: number,
    fr: number,
    whole: number,
    tol: number,
    depth: number,
  ): number => {
    const m = (l + r) / 2
    const lm = (l + m) / 2
    const rm = (m + r) / 2
    const flm = at(lm)
    const frm = at(rm)
    const left = simpsonPanel(l, m, fl, flm, fm)
    const right = simpsonPanel(m, r, fm, frm, fr)
    const delta = left + right - whole
    if (depth <= 0 || evaluations >= SIMPSON_EVALUATION_CAP || Math.abs(delta) <= 15 * tol) {
      // A panel accepted at the depth limit or the evaluation cap was not resolved to the tolerance.
      if (Math.abs(delta) > 15 * tol) resolved = false
      return left + right + delta / 15
    }
    return recurse(l, m, fl, flm, fm, left, tol / 2, depth - 1) + recurse(m, r, fm, frm, fr, right, tol / 2, depth - 1)
  }
  const fa = at(a)
  const fb = at(b)
  const fm = at((a + b) / 2)
  const value = recurse(a, b, fa, fm, fb, simpsonPanel(a, b, fa, fm, fb), options.tol ?? 1e-10, options.maxDepth ?? 50)
  return { value, evaluations, converged: resolved, status: resolved ? 'converged' : 'completed' }
}

/**
 * The tanh-sinh nodes are taken for |t| up to this value: past it the weights underflow (cosh(u)^2 overflows from u = 355,
 * t = 6.1) and the offset from the end point is below the smallest double. A smaller cut (4, until now) lost the tail of an
 * end-point singularity stronger than x^-0.6: x^-0.9 on (0, 1] came out 0.02% short, because the mass within 1e-37 of the
 * end point is 1e-3.7 of the integral. Nodes that round to an end point, or have no weight, are skipped. The grid
 * t = k h is exact in binary, so the nodes inside the old range are the same numbers as before.
 */
const TANH_SINH_TMAX = 6.5

/**
 * Tanh-sinh (double-exponential) quadrature (Takahasi and Mori): the substitution x = tanh((pi/2) sinh t) makes the
 * trapezoidal rule converge double-exponentially, even with endpoint singularities. Levels halve the step until two
 * estimates agree.
 *
 * @param f - The integrand (vectorised over a 1-D value).
 * @param a - Lower limit.
 * @param b - Upper limit.
 * @param options - Tolerance (default 1e-12) and maximum level (default 8); `tracer`, `policy` and `parent` record a
 * step per level.
 * @returns The value (differentiable in f's parameters) and the levels used; `converged` is false (status `completed`)
 *   when two levels never agreed within the maximum level. A singularity at the lower end point is integrated to its
 *   tail (the nodes are measured from the end point, down to the smallest double); at an upper end point other than 0
 *   the node x = b - offset rounds to the grid of b, so the part of the integral within about 1e-16 |b| of it is lost
 *   (1 / sqrt(1 - x^2) on [-1, 1] is 7e-9 short): integrate from the singular end, or substitute, for those.
 * @example
 * ```ts
 * import { tanhSinh } from 'omai-engine/numerics/quadrature'
 * import { item, log } from 'omai-engine/tensor'
 * Math.abs(item(tanhSinh((x) => log(x), 0, 1).value) + 1) < 1e-10 // => true
 * ```
 */
export function tanhSinh(
  f: (x: Value) => Value,
  a: number,
  b: number,
  options: { readonly tol?: number; readonly maxLevel?: number } & TraceTarget = {},
): { readonly value: Value; readonly levels: number; readonly converged: boolean; readonly status: RunStatus } {
  const estimates: number[] = []
  const changes: number[] = []
  const number = (v: Value): number => item(primalOf(v))
  return traceGrid(
    'tanh-sinh',
    options,
    {
      estimate: { description: 'the estimate of the level' },
      change: { description: 'how far it moved from the level before', direction: 'lower', quantity: 'change' },
    },
    () =>
      tanhSinhLevels(f, a, b, options, (next, previous) => {
        estimates.push(number(next))
        changes.push(Math.abs(number(next) - number(previous)))
      }),
    () => ({ estimate: estimates, change: changes }),
    (r) => endOf(number(r.value), r.converged, 'two levels agree', 'no two levels agreed within the maximum level'),
  )
}

/** The levels themselves; `onLevel` hears each estimate with the one before. */
function tanhSinhLevels(
  f: (x: Value) => Value,
  a: number,
  b: number,
  options: { readonly tol?: number; readonly maxLevel?: number },
  onLevel: (next: Value, previous: Value) => void,
): { readonly value: Value; readonly levels: number; readonly converged: boolean; readonly status: RunStatus } {
  const half = (b - a) / 2
  const estimate = (h: number): Value => {
    const ts: number[] = []
    for (let t = -TANH_SINH_TMAX; t <= TANH_SINH_TMAX + 1e-12; t += h) ts.push(t)
    const xs: number[] = []
    const ws: number[] = []
    for (const t of ts) {
      const u = (Math.PI / 2) * Math.sinh(t)
      const w = (h * (Math.PI / 2) * Math.cosh(t)) / Math.cosh(u) ** 2
      // The node is measured from the nearer end point, by (b - a) / (1 + exp(2 |u|)): mid + half tanh(u) loses everything
      // below 1e-16 of the end point (1 / sqrt(x) on [0, 1] came out 1e-8 short), this keeps the offset exactly.
      const offset = (b - a) / (1 + Math.exp(2 * Math.abs(u)))
      const x = u < 0 ? a + offset : b - offset
      // Skip nodes that round to the endpoints (the integrand may be singular there).
      if (x <= Math.min(a, b) || x >= Math.max(a, b) || w === 0) continue
      xs.push(x)
      ws.push(half * w)
    }
    const fx = f(fromStorage(Float64Array.from(xs), [xs.length], 'float64'))
    return sum(mul(fx, fromStorage(Float64Array.from(ws), [ws.length], 'float64')))
  }
  let h = 0.5
  let previous = estimate(h)
  for (let level = 1; level <= (options.maxLevel ?? 8); level++) {
    h /= 2
    const next = estimate(h)
    onLevel(next, previous)
    if (
      Math.abs(item(primalOf(next)) - item(primalOf(previous))) <=
      (options.tol ?? 1e-12) * Math.max(1, Math.abs(item(primalOf(next))))
    ) {
      return { value: next, levels: level, converged: true, status: 'converged' }
    }
    previous = next
  }
  return { value: previous, levels: options.maxLevel ?? 8, converged: false, status: 'completed' }
}
