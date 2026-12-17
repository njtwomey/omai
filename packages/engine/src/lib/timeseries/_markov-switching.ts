// The mathematics of a Markov-switching autoregression as a hidden Markov model: the states of the chain, the chain
// itself, the likelihood with its gradient by forward-backward, the M-step, the start of a fit and the exact moments of
// the forecasts.

import { lstsq, solve } from '../numerics/linalg/index.ts'
import { type ChainModel, forwardBackward } from '../pgm/index.ts'
import { quantile } from '../stats/index.ts'
import { stationaryDistribution } from '../stochastic/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  expandDims,
  fromStorage,
  log,
  matmul,
  mul,
  ones,
  square,
  sub,
  sum,
  type Tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'

/** The parameters of a switching autoregression, one row or entry a regime. */
export interface Switching {
  readonly transition: number[][]
  readonly means: number[]
  readonly coefficients: number[][]
  readonly variances: number[]
}

/** Which of them differ between regimes. */
export interface SwitchingFlags {
  readonly mean: boolean
  readonly coefficients: boolean
  readonly variance: boolean
}

/** A series laid out for a switching model. */
export interface Layout {
  /** Regimes, the autoregressive order and whether the lags are taken about the regime means. */
  readonly K: number
  readonly p: number
  readonly centred: boolean
  readonly switching: SwitchingFlags
  /** The states of the chain: `history[h][i]` is the regime i steps back in state h. */
  readonly history: number[][]
  /** The observations the likelihood is of (all but the first p), their lags and the products of the lags. */
  readonly T: number
  readonly y: Tensor
  readonly lags: Tensor
  readonly outer: Tensor
  /** The smallest variance a regime may have. */
  readonly floor: number
}

/** The most states the chain may have. */
export const MAX_STATES = 128

const f64 = (values: ArrayLike<number>, shape: readonly number[]): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [...shape], 'float64')

const sumOf = (values: readonly number[]): number => values.reduce((a, b) => a + b, 0)

/** Lay a series out: the chain holds the last p + 1 regimes when the lags are taken about the means. */
export function layoutOf(
  series: ArrayLike<number>,
  K: number,
  p: number,
  centred: boolean,
  switching: SwitchingFlags,
): Layout {
  const depth = centred ? p : 0
  const H = K ** (depth + 1)
  const history = Array.from({ length: H }, (_, h) =>
    Array.from({ length: depth + 1 }, (_, i) => Math.floor(h / K ** i) % K),
  )
  const T = series.length - p
  const d = Math.max(p, 1)
  const y = f64(Array.from(series).slice(p), [T])
  const lagValues = Array.from({ length: T }, (_, t) =>
    Array.from({ length: d }, (_, i) => (p === 0 ? 0 : (series[t + p - 1 - i] ?? 0))),
  )
  const lags = f64(lagValues.flat(), [T, d])
  const outer = f64(
    lagValues.flatMap((row) => row.flatMap((a) => row.map((b) => a * b))),
    [T, d * d],
  )
  const all = Array.from(series)
  const centre = sumOf(all) / all.length
  const spread = sumOf(all.map((v) => (v - centre) ** 2)) / all.length
  return { K, p, centred, switching, history, T, y, lags, outer, floor: 1e-4 * (spread || 1) }
}

/** The part of each state's prediction that does not depend on the lags. */
function offsets(layout: Layout, params: Switching): number[] {
  return layout.history.map((h) => {
    const k = h[0] ?? 0
    let c = params.means[k] ?? 0
    if (layout.centred)
      for (let i = 0; i < layout.p; i++) c -= (params.coefficients[k]?.[i] ?? 0) * (params.means[h[i + 1] ?? 0] ?? 0)
    return c
  })
}

/** The error of each observation under each state `[T, H]`. */
function residuals(layout: Layout, params: Switching): Tensor {
  const d = Math.max(layout.p, 1)
  const phi = f64(
    layout.history.flatMap((h) => Array.from({ length: d }, (_, i) => params.coefficients[h[0] ?? 0]?.[i] ?? 0)),
    [layout.history.length, d],
  )
  const c = f64(offsets(layout, params), [1, layout.history.length])
  const fitted = add(matmul(layout.lags, transpose(phi)), c)
  return sub(expandDims(layout.y, 1), fitted) as Tensor
}

/** The encoding of parameters as one unconstrained vector: transition logits, means, coefficients, log variances. */
export function encode(layout: Layout, params: Switching): number[] {
  const { K, switching } = layout
  const logits = params.transition.flatMap((row) => {
    const last = Math.log(Math.max(row[K - 1] ?? 0, 1e-12))
    return row.slice(0, K - 1).map((v) => Math.log(Math.max(v, 1e-12)) - last)
  })
  const means = switching.mean ? params.means : params.means.slice(0, 1)
  const coefficients = (switching.coefficients ? params.coefficients : params.coefficients.slice(0, 1)).flat()
  const variances = switching.variance ? params.variances : params.variances.slice(0, 1)
  return [...logits, ...means, ...coefficients, ...variances.map(Math.log)]
}

/** The parameters a vector stands for. */
export function decode(layout: Layout, x: ArrayLike<number>): Switching {
  const { K, p, switching } = layout
  let at = 0
  const next = (n: number): number[] => {
    const out = Array.from({ length: n }, (_, i) => x[at + i] ?? 0)
    at += n
    return out
  }
  const transition = Array.from({ length: K }, () => {
    const z = [...next(K - 1), 0]
    const top = Math.max(...z)
    const e = z.map((v) => Math.exp(v - top))
    const total = sumOf(e)
    return e.map((v) => v / total)
  })
  const means = next(switching.mean ? K : 1)
  const groups = switching.coefficients ? K : 1
  const coefficients = Array.from({ length: groups }, () => next(p))
  const variances = next(switching.variance ? K : 1).map((v) => Math.max(Math.exp(v), layout.floor))
  const spread = <V>(values: V[]): V[] => Array.from({ length: K }, (_, k) => (values[k] ?? values[0]) as V)
  return {
    transition,
    means: spread(means),
    coefficients: spread(coefficients).map((row) => [...row]),
    variances: spread(variances),
  }
}

/** The stationary distribution of a transition matrix. */
export const stationaryOf = (transition: number[][]): number[] => Array.from(toFlat(stationaryDistribution(transition)))

/** The hidden Markov model of a series under given parameters, starting from the stationary distribution. */
export function chainOf(layout: Layout, params: Switching): ChainModel {
  const { history, K } = layout
  const H = history.length
  const depth = (history[0]?.length ?? 1) - 1
  const P = params.transition
  const pi = stationaryOf(P)
  const R = residuals(layout, params)
  const v = f64(
    history.map((h) => params.variances[h[0] ?? 0] ?? 1),
    [1, H],
  )
  const logEmission = mul(-0.5, add(log(mul(2 * Math.PI, v)), div(square(R), v)))
  const logInitial = history.map((h) => {
    let out = Math.log(pi[h[depth] ?? 0] ?? 0)
    for (let i = depth - 1; i >= 0; i--) out += Math.log(P[h[i + 1] ?? 0]?.[h[i] ?? 0] ?? 0)
    return out
  })
  // State h moves to the state that pushes a new regime onto h and forgets the oldest.
  const reach = K ** depth
  const logTransition = history.map((h, from) =>
    Array.from({ length: H }, (_, to) => {
      if (depth > 0 && Math.floor(to / K) !== from % reach) return Number.NEGATIVE_INFINITY
      return Math.log(P[h[0] ?? 0]?.[history[to]?.[0] ?? 0] ?? 0)
    }),
  )
  return { logInitial, logTransition, logEmission: toArray(logEmission) as number[][] }
}

/** The likelihood of a series under given parameters and what forward-backward says about its regimes. */
export interface Evaluation {
  readonly params: Switching
  readonly logLikelihood: number
  /** The posterior of each state at each step given every observation `[T, H]`, and given those up to it. */
  readonly smoothed: number[][]
  readonly filtered: number[][]
  /** The expected moves between regimes and the expected regime the chain starts in. */
  readonly moves: number[][]
  readonly first: number[]
}

/** Run forward-backward and collect the expected counts of the moves. */
export function evaluate(layout: Layout, params: Switching): Evaluation {
  const { history, K } = layout
  const depth = (history[0]?.length ?? 1) - 1
  const chain = chainOf(layout, params)
  const moves = Array.from({ length: K }, () => Array.from({ length: K }, () => 0))
  const first = Array.from({ length: K }, () => 0)
  const count = (from: number, to: number, weight: number): void => {
    const row = moves[from] as number[]
    row[to] = (row[to] ?? 0) + weight
  }
  let fb: { logLikelihood: number; posteriors: number[][]; forward: number[][] }
  if (depth === 0) {
    const full = forwardBackward(chain)
    for (const step of full.pairwise)
      for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) count(i, j, step[i]?.[j] ?? 0)
    fb = full
  } else {
    // The move into step t is part of its state, so the marginals carry the counts.
    fb = forwardBackward(chain, { pairwise: false })
    for (let t = 1; t < fb.posteriors.length; t++)
      history.forEach((h, s) => {
        count(h[1] ?? 0, h[0] ?? 0, fb.posteriors[t]?.[s] ?? 0)
      })
  }
  // The state at the first step holds the moves before it.
  history.forEach((h, s) => {
    const weight = fb.posteriors[0]?.[s] ?? 0
    for (let i = 0; i < depth; i++) count(h[i + 1] ?? 0, h[i] ?? 0, weight)
    const oldest = h[depth] ?? 0
    first[oldest] = (first[oldest] ?? 0) + weight
  })
  return { params, logLikelihood: fb.logLikelihood, smoothed: fb.posteriors, filtered: fb.forward, moves, first }
}

/** The gradient of the log prior of the first regime through the stationary distribution: `P[i][j] pi[i] (v[j] - (P v)[i])`. */
function startPull(transition: number[][], first: number[]): number[][] {
  const pi = stationaryOf(transition)
  // d pi = pi dP (I - P + 1)^-1, so the pull of each move is pi times the solution of this system.
  const system = transition.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - v + 1))
  const v = Array.from(
    toFlat(
      solve(
        system,
        first.map((g, k) => g / Math.max(pi[k] ?? 0, 1e-300)),
      ),
    ),
  )
  return transition.map((row, i) => {
    const mean = row.reduce((a, q, j) => a + q * (v[j] ?? 0), 0)
    return row.map((q, j) => q * (pi[i] ?? 0) * ((v[j] ?? 0) - mean))
  })
}

/** Sums over the steps, one column a state, that the gradient and the M-step are built from. */
function weighted(layout: Layout, evaluation: Evaluation) {
  const gamma = asTensor(evaluation.smoothed, 'float64')
  const lagsT = transpose(layout.lags)
  const rows = (x: Value): number[][] => toArray(x) as number[][]
  const column = (x: Value): number[] => Array.from(toFlat(sum(x, 0)))
  const yColumn = expandDims(layout.y, 1)
  const R = residuals(layout, evaluation.params)
  const gR = mul(gamma, R)
  return {
    gamma,
    /** The expected number of steps in each state. */
    count: column(gamma),
    /** Sums of the errors and of their squares. */
    errors: column(gR),
    squares: column(mul(gR, R)),
    /** Lags times errors `[d][H]`. */
    lagErrors: rows(matmul(lagsT, gR)),
    /** Sums of y, of the lags, of lags times y and of the products of the lags. */
    y: column(mul(gamma, yColumn)),
    lags: rows(matmul(lagsT, gamma)),
    lagY: rows(matmul(lagsT, mul(gamma, yColumn))),
    products: rows(matmul(transpose(layout.outer), gamma)),
  }
}

/** The gradient of the log likelihood with respect to the vector of {@link encode}, by Fisher's identity. */
export function gradientOf(layout: Layout, evaluation: Evaluation): number[] {
  const { K, p, centred, switching, history } = layout
  const { params, moves, first } = evaluation
  const sums = weighted(layout, evaluation)
  const pull = startPull(params.transition, first)
  const logits = params.transition.flatMap((row, i) => {
    const total = sumOf(moves[i] ?? [])
    return row.slice(0, K - 1).map((q, j) => (moves[i]?.[j] ?? 0) - q * total + (pull[i]?.[j] ?? 0))
  })
  const means = Array.from({ length: K }, () => 0)
  const groups = switching.coefficients ? K : 1
  const coefficients = Array.from({ length: groups * p }, () => 0)
  const variances = Array.from({ length: K }, () => 0)
  history.forEach((h, s) => {
    const k = h[0] ?? 0
    const v = params.variances[k] ?? 1
    const error = (sums.errors[s] ?? 0) / v
    means[k] = (means[k] ?? 0) + error
    const g = switching.coefficients ? k : 0
    for (let i = 0; i < p; i++) {
      const lagged = centred ? (params.means[h[i + 1] ?? 0] ?? 0) : 0
      const at = g * p + i
      coefficients[at] = (coefficients[at] ?? 0) + (sums.lagErrors[i]?.[s] ?? 0) / v - lagged * error
      if (centred) {
        const m = h[i + 1] ?? 0
        means[m] = (means[m] ?? 0) - (params.coefficients[k]?.[i] ?? 0) * error
      }
    }
    variances[k] = (variances[k] ?? 0) + 0.5 * ((sums.squares[s] ?? 0) / v - (sums.count[s] ?? 0))
  })
  return [
    ...logits,
    ...(switching.mean ? means : [sumOf(means)]),
    ...coefficients,
    ...(switching.variance ? variances : [sumOf(variances)]),
  ]
}

/** The transition matrix that maximises the expected log likelihood of the moves and of the stationary start. */
function transitionStep(moves: number[][], first: number[]): number[][] {
  const normalise = (row: number[]): number[] => {
    const total = sumOf(row)
    return row.map((v) => v / total)
  }
  let next = moves.map((row) => normalise(row.map((v) => v + 1e-10)))
  for (let iteration = 0; iteration < 50; iteration++) {
    const pull = startPull(next, first)
    const better = next.map((_, i) =>
      normalise((moves[i] ?? []).map((n, j) => Math.max(n + (pull[i]?.[j] ?? 0), 1e-10))),
    )
    const change = Math.max(...better.flatMap((row, i) => row.map((v, j) => Math.abs(v - (next[i]?.[j] ?? 0)))))
    next = better
    if (change < 1e-12) break
  }
  return next
}

/** The least-squares solution of normal equations held as rows, with a ridge too small to matter. */
function normal(xx: number[][], xy: number[]): number[] {
  const n = xy.length
  if (n === 0) return []
  const scale = Math.max(...xx.map((row, i) => Math.abs(row[i] ?? 0)), 1)
  const ridged = xx.map((row, i) => row.map((v, j) => (i === j ? v + 1e-12 * scale : v)))
  return Array.from(toFlat(solve(ridged, xy)))
}

/** Normal equations being built up. */
function equations(n: number) {
  const xx = Array.from({ length: n }, () => Array.from({ length: n }, () => 0))
  const xy = Array.from({ length: n }, () => 0)
  return {
    xx,
    xy,
    add(i: number, j: number, v: number): void {
      const row = xx[i] as number[]
      row[j] = (row[j] ?? 0) + v
    },
    to(i: number, v: number): void {
      xy[i] = (xy[i] ?? 0) + v
    },
  }
}

/**
 * One M-step: the transitions from the expected moves; the means and coefficients by weighted least squares (together
 * for a regression, one after the other when the lags are taken about the means); the variances from the errors left.
 */
export function mstep(layout: Layout, evaluation: Evaluation): Switching {
  const { K, p, centred, switching, history } = layout
  const before = evaluation.params
  const sums = weighted(layout, evaluation)
  const transition = transitionStep(evaluation.moves, evaluation.first)
  const groups = switching.coefficients ? K : 1
  const na = switching.mean ? K : 1
  const d = Math.max(p, 1)
  let means: number[]
  let coefficients: number[][]
  const spread = (values: number[]): number[] => Array.from({ length: K }, (_, k) => values[k] ?? values[0] ?? 0)
  const lagsOf = (flat: number[], offset: number): number[][] =>
    Array.from({ length: K }, (_, k) =>
      Array.from({ length: p }, (_, i) => flat[offset + (switching.coefficients ? k : 0) * p + i] ?? 0),
    )
  if (centred && p > 0) {
    // The means, given the coefficients.
    const mean = equations(na)
    history.forEach((h, s) => {
      const k = h[0] ?? 0
      const v = before.variances[k] ?? 1
      const a = Array.from({ length: na }, () => 0)
      const at = (regime: number): number => (switching.mean ? regime : 0)
      a[at(k)] = (a[at(k)] ?? 0) + 1
      let target = sums.y[s] ?? 0
      for (let i = 0; i < p; i++) {
        const phi = before.coefficients[k]?.[i] ?? 0
        const m = at(h[i + 1] ?? 0)
        a[m] = (a[m] ?? 0) - phi
        target -= phi * (sums.lags[i]?.[s] ?? 0)
      }
      a.forEach((ai, i) => {
        mean.to(i, (ai * target) / v)
        for (let j = 0; j < na; j++) mean.add(i, j, (ai * (a[j] ?? 0) * (sums.count[s] ?? 0)) / v)
      })
    })
    means = spread(normal(mean.xx, mean.xy))
    // The coefficients, given the means.
    const lag = equations(groups * p)
    history.forEach((h, s) => {
      const k = h[0] ?? 0
      const v = before.variances[k] ?? 1
      const base = (switching.coefficients ? k : 0) * p
      const mu = means[k] ?? 0
      const count = sums.count[s] ?? 0
      const M = Array.from({ length: p }, (_, i) => means[h[i + 1] ?? 0] ?? 0)
      for (let i = 0; i < p; i++) {
        const mi = M[i] ?? 0
        const li = sums.lags[i]?.[s] ?? 0
        const rhs = (sums.lagY[i]?.[s] ?? 0) - mu * li - mi * ((sums.y[s] ?? 0) - mu * count)
        lag.to(base + i, rhs / v)
        for (let j = 0; j < p; j++) {
          const mj = M[j] ?? 0
          const lj = sums.lags[j]?.[s] ?? 0
          const product = (sums.products[i * d + j]?.[s] ?? 0) - li * mj - mi * lj + mi * mj * count
          lag.add(base + i, base + j, product / v)
        }
      }
    })
    coefficients = lagsOf(normal(lag.xx, lag.xy), 0)
  } else {
    const joint = equations(na + groups * p)
    history.forEach((h, s) => {
      const k = h[0] ?? 0
      const v = before.variances[k] ?? 1
      const a = switching.mean ? k : 0
      const base = na + (switching.coefficients ? k : 0) * p
      joint.add(a, a, (sums.count[s] ?? 0) / v)
      joint.to(a, (sums.y[s] ?? 0) / v)
      for (let i = 0; i < p; i++) {
        const li = (sums.lags[i]?.[s] ?? 0) / v
        joint.add(a, base + i, li)
        joint.add(base + i, a, li)
        joint.to(base + i, (sums.lagY[i]?.[s] ?? 0) / v)
        for (let j = 0; j < p; j++) joint.add(base + i, base + j, (sums.products[i * d + j]?.[s] ?? 0) / v)
      }
    })
    const solved = normal(joint.xx, joint.xy)
    means = spread(solved.slice(0, na))
    coefficients = lagsOf(solved, na)
  }
  const after = { transition, means, coefficients, variances: before.variances }
  const R = residuals(layout, after)
  const squares = Array.from(toFlat(sum(mul(sums.gamma, square(R)), 0)))
  const bySt = Array.from({ length: K }, () => 0)
  const nByK = Array.from({ length: K }, () => 0)
  history.forEach((h, s) => {
    const k = h[0] ?? 0
    bySt[k] = (bySt[k] ?? 0) + (squares[s] ?? 0)
    nByK[k] = (nByK[k] ?? 0) + (sums.count[s] ?? 0)
  })
  const variances = spread(switching.variance ? bySt.map((v, k) => v / (nByK[k] || 1)) : [sumOf(bySt) / layout.T]).map(
    (v) => Math.max(v, layout.floor),
  )
  return { ...after, variances }
}

/**
 * Where a fit starts: one autoregression fitted to everything, the regimes' means spread over the quantiles of what it
 * leaves (or their variances spread about its error variance), each regime likely to go on.
 */
export function startOf(layout: Layout, series: ArrayLike<number>): Switching {
  const { K, p, centred, switching, T } = layout
  const y = Array.from(series).slice(p)
  let intercept = sumOf(y) / T
  let phi: number[] = []
  let errors = y.map((v) => v - intercept)
  if (p > 0) {
    const X = concat([ones([T, 1]), layout.lags], 1)
    const solved = Array.from(toFlat(lstsq(X, layout.y)))
    intercept = solved[0] ?? 0
    phi = solved.slice(1)
    errors = Array.from(toFlat(sub(layout.y, matmul(X, f64(solved, [solved.length])))))
  }
  const variance = Math.max(sumOf(errors.map((e) => e * e)) / T, layout.floor)
  const spreadOver = centred ? y : errors
  const centre = centred ? sumOf(y) / T : intercept
  const means = Array.from({ length: K }, (_, k) => {
    if (!switching.mean) return centre
    const q = quantile(f64(spreadOver, [spreadOver.length]), (k + 0.5) / K)
    return centred ? q : intercept + q
  })
  const factor = switching.mean ? 2 : 5
  return {
    transition: Array.from({ length: K }, (_, i) =>
      Array.from({ length: K }, (_, j) => (i === j ? 0.9 : 0.1 / (K - 1))),
    ),
    means,
    coefficients: Array.from({ length: K }, () => [...phi]),
    variances: Array.from({ length: K }, (_, k) =>
      switching.variance ? variance * factor ** (k - (K - 1) / 2) : variance,
    ),
  }
}

/** The order the regimes are named in: by mean, or by variance or first coefficient where the means are shared. */
export function orderOf(layout: Layout, params: Switching): number[] {
  const { switching } = layout
  const of = (k: number): number =>
    switching.mean
      ? (params.means[k] ?? 0)
      : switching.variance
        ? (params.variances[k] ?? 0)
        : (params.coefficients[k]?.[0] ?? 0)
  return Array.from({ length: layout.K }, (_, k) => k).sort((a, b) => of(a) - of(b))
}

/** Parameters with the regimes in a given order. */
export function relabel(params: Switching, order: readonly number[]): Switching {
  const pick = <V>(values: readonly V[]): V[] => order.map((k) => values[k] as V)
  return {
    transition: pick(params.transition).map((row) => pick(row)),
    means: pick(params.means),
    coefficients: pick(params.coefficients),
    variances: pick(params.variances),
  }
}

/** The probabilities of the regimes from those of the states `[T, K]`, the regimes in a given order. */
export function byRegime(layout: Layout, states: number[][], order: readonly number[]): number[][] {
  return states.map((row) => {
    const out = Array.from({ length: layout.K }, () => 0)
    layout.history.forEach((h, s) => {
      out[h[0] ?? 0] = (out[h[0] ?? 0] ?? 0) + (row[s] ?? 0)
    })
    return order.map((k) => out[k] ?? 0)
  })
}

/**
 * The exact mean and variance of each of the next `horizon` values, and the probabilities of the regimes there: the
 * first two moments of a jump linear system, carried one step at a time for each regime.
 */
export function ahead(
  layout: Layout,
  params: Switching,
  series: ArrayLike<number>,
  last: number[],
  horizon: number,
): { readonly mean: number[]; readonly variance: number[]; readonly probabilities: number[][] } {
  const { K, p, centred, history } = layout
  const n = series.length
  const d = Math.max(p, 1)
  const offset = (k: number): number => (centred ? (params.means[k] ?? 0) : 0)
  const constant = (k: number): number => (centred ? 0 : (params.means[k] ?? 0))
  let weight = Array.from({ length: K }, () => 0)
  let first = Array.from({ length: K }, () => zeros([d, 1]) as Value)
  let second = Array.from({ length: K }, () => zeros([d, d]) as Value)
  history.forEach((h, s) => {
    const k = h[0] ?? 0
    const f = last[s] ?? 0
    const z = f64(
      Array.from({ length: d }, (_, i) => (p === 0 ? 0 : (series[n - 1 - i] ?? 0) - offset(h[i] ?? 0))),
      [d, 1],
    )
    weight[k] = (weight[k] ?? 0) + f
    first[k] = add(first[k] as Value, mul(f, z))
    second[k] = add(second[k] as Value, mul(f, matmul(z, transpose(z))))
  })
  // The companion matrix of each regime and the unit vector of the newest value.
  const companion = Array.from({ length: K }, (_, k) =>
    f64(
      Array.from({ length: d * d }, (_, at) => {
        const [i, j] = [Math.floor(at / d), at % d]
        return i === 0 ? (params.coefficients[k]?.[j] ?? 0) : i === j + 1 ? 1 : 0
      }),
      [d, d],
    ),
  )
  const e = f64(
    Array.from({ length: d }, (_, i) => (i === 0 ? 1 : 0)),
    [d, 1],
  )
  const ee = matmul(e, transpose(e))
  const mean: number[] = []
  const variance: number[] = []
  const probabilities: number[][] = []
  for (let step = 0; step < horizon; step++) {
    const into = (j: number, values: readonly Value[], shape: number[]): Value =>
      values.reduce((a, v, i) => add(a, mul(params.transition[i]?.[j] ?? 0, v)), zeros(shape) as Value)
    const nextWeight = weight.map((_, j) => weight.reduce((a, w, i) => a + w * (params.transition[i]?.[j] ?? 0), 0))
    const nextFirst: Value[] = []
    const nextSecond: Value[] = []
    for (let k = 0; k < K; k++) {
      const F = companion[k] as Tensor
      const moved = matmul(F, into(k, first, [d, 1]))
      const c = constant(k)
      const v = params.variances[k] ?? 0
      const w = nextWeight[k] ?? 0
      nextFirst.push(add(moved, mul(c * w, e)))
      const cross = mul(c, matmul(moved, transpose(e)))
      nextSecond.push(
        add(
          add(matmul(matmul(F, into(k, second, [d, d])), transpose(F)), add(cross, transpose(cross))),
          mul(w * (c * c + v), ee),
        ),
      )
    }
    weight = nextWeight
    first = nextFirst
    second = nextSecond
    let m1 = 0
    let m2 = 0
    for (let k = 0; k < K; k++) {
      const a = toFlat(first[k] as Value)[0] ?? 0
      const b = toFlat(second[k] as Value)[0] ?? 0
      const mu = offset(k)
      const w = weight[k] ?? 0
      m1 += a + mu * w
      m2 += b + 2 * mu * a + mu * mu * w
    }
    mean.push(m1)
    variance.push(Math.max(m2 - m1 * m1, 0))
    probabilities.push([...weight])
  }
  return { mean, variance, probabilities }
}
