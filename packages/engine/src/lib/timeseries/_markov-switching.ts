// The mathematics of a Markov-switching autoregression as a hidden Markov model: the states of the chain, the chain
// itself, the likelihood with its gradient by forward-backward, the M-step, the start of a fit and the exact moments of
// the forecasts. Everything between the series and the numbers a solver reads is written with tensor operations, one row
// for each state of the chain.

import { lstsq, solve } from '../numerics/linalg/index.ts'
import { type ChainModel, forwardBackward } from '../pgm/index.ts'
import { quantile } from '../stats/index.ts'
import { stationaryDistribution } from '../stochastic/index.ts'
import {
  abs,
  add,
  arange,
  argsort,
  asTensor,
  broadcastTo,
  cast,
  concat,
  div,
  equal,
  exp,
  expandDims,
  eye,
  floor,
  full,
  item,
  log,
  matmul,
  max,
  maximum,
  mean,
  mod,
  mul,
  oneHot,
  ones,
  pow,
  reshape,
  scatterAdd,
  sizeOf,
  sliceAxis,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  transpose,
  type Value,
  where,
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
  /** The same as a tensor `[H, depth + 1]`, and its first column `[H]`: the regime each state is in now. */
  readonly regimes: Tensor
  readonly now: Tensor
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

/** The sum of the values of `x` over the states that are in each regime, `[K]`: `x` is `[H]` and `regime` too. */
const perRegime = (x: Value, regime: Value, K: number): Value =>
  scatterAdd([K], reshape(regime, [-1]), reshape(x, [-1]), 0)

/** Lay a series out: the chain holds the last p + 1 regimes when the lags are taken about the means. */
export function layoutOf(
  series: TensorLike,
  K: number,
  p: number,
  centred: boolean,
  switching: SwitchingFlags,
): Layout {
  const depth = centred ? p : 0
  const H = K ** (depth + 1)
  // The regime i steps back in state h is the digit i of h written in base K.
  const regimes = mod(floor(div(expandDims(arange(H), 1), pow(K, arange(depth + 1)))), K) as Tensor
  const now = reshape(sliceAxis(regimes, 1, 0, 1), [H]) as Tensor
  const s = asTensor(series, 'float64') as Tensor<'float64'>
  const n = sizeOf(s.shape)
  const T = n - p
  const d = Math.max(p, 1)
  const y = sliceAxis(s, 0, p, n) as Tensor<'float64'>
  // Row t of the lags is the p values before y[t], the newest first.
  const lags = (
    p === 0 ? zeros([T, 1]) : take(s, sub(add(expandDims(arange(T), 1), p - 1), arange(p)))
  ) as Tensor<'float64'>
  const outer = reshape(mul(expandDims(lags, 2), expandDims(lags, 1)), [T, d * d]) as Tensor<'float64'>
  const spread = item(mean(square(sub(s, mean(s)))))
  return {
    K,
    p,
    centred,
    switching,
    history: toArray(regimes) as number[][],
    regimes,
    now,
    T,
    y,
    lags,
    outer,
    floor: 1e-4 * (spread || 1),
  }
}

/** The part of each state's prediction that does not depend on the lags `[H]`. */
function offsets(layout: Layout, params: Switching): Value {
  const means = asTensor(params.means, 'float64')
  const base = take(means, layout.now)
  if (!layout.centred || layout.p === 0) return base
  const phi = take(asTensor(params.coefficients, 'float64'), layout.now)
  const lagged = take(means, sliceAxis(layout.regimes, 1, 1, layout.p + 1))
  return sub(base, sum(mul(phi, lagged), 1))
}

/** The error of each observation under each state `[T, H]`. */
function residuals(layout: Layout, params: Switching): Tensor {
  const H = layout.history.length
  const phi = layout.p === 0 ? zeros([H, 1]) : take(asTensor(params.coefficients, 'float64'), layout.now)
  const fitted = add(matmul(layout.lags, transpose(phi)), reshape(offsets(layout, params), [1, H]))
  return sub(expandDims(layout.y, 1), fitted) as Tensor
}

/** The encoding of parameters as one unconstrained vector: transition logits, means, coefficients, log variances. */
export function encode(layout: Layout, params: Switching): number[] {
  const { K, p, switching } = layout
  const logP = log(maximum(asTensor(params.transition, 'float64'), 1e-12))
  const logits = reshape(sub(sliceAxis(logP, 1, 0, K - 1), sliceAxis(logP, 1, K - 1, K)), [K * (K - 1)])
  const means = asTensor(switching.mean ? params.means : params.means.slice(0, 1), 'float64')
  const groups = switching.coefficients ? K : 1
  const coefficients =
    p === 0 ? zeros([0]) : reshape(asTensor(params.coefficients.slice(0, groups), 'float64'), [groups * p])
  const variances = log(asTensor(switching.variance ? params.variances : params.variances.slice(0, 1), 'float64'))
  return toFlat(concat([logits, means, coefficients, variances]))
}

/** The parameters a vector stands for. */
export function decode(layout: Layout, x: TensorLike): Switching {
  const { K, p, switching } = layout
  const z = asTensor(x, 'float64')
  let at = 0
  const next = (n: number): Tensor => {
    const out = sliceAxis(z, 0, at, at + n) as Tensor
    at += n
    return out
  }
  const logits = concat([reshape(next(K * (K - 1)), [K, K - 1]), zeros([K, 1])], 1)
  const e = exp(sub(logits, max(logits, 1, true)))
  const transition = div(e, sum(e, 1, true))
  const means = broadcastTo(next(switching.mean ? K : 1), [K])
  const groups = switching.coefficients ? K : 1
  const coefficients = broadcastTo(reshape(next(groups * p), [groups, p]), [K, p])
  const variances = broadcastTo(maximum(exp(next(switching.variance ? K : 1)), layout.floor), [K])
  return {
    transition: toArray(transition) as number[][],
    means: toFlat(means),
    coefficients: toArray(coefficients) as number[][],
    variances: toFlat(variances),
  }
}

/** The stationary distribution of a transition matrix. */
export const stationaryOf = (transition: number[][]): number[] => toFlat(stationaryDistribution(transition))

/** The hidden Markov model of a series under given parameters, starting from the stationary distribution. */
export function chainOf(layout: Layout, params: Switching): ChainModel {
  const { K, regimes } = layout
  const H = layout.history.length
  const depth = (regimes.shape[1] ?? 1) - 1
  const logP = reshape(log(asTensor(params.transition, 'float64')), [K * K])
  const v = reshape(take(asTensor(params.variances, 'float64'), layout.now), [1, H])
  const logEmission = mul(-0.5, add(log(mul(2 * Math.PI, v)), div(square(residuals(layout, params)), v)))
  // The chain starts in the stationary distribution of its oldest regime and moves on through the newer ones.
  const regime = (i: number): Value => reshape(sliceAxis(regimes, 1, i, i + 1), [H])
  let logInitial = take(log(asTensor(stationaryOf(params.transition), 'float64')), regime(depth))
  for (let i = depth - 1; i >= 0; i--) logInitial = add(logInitial, take(logP, add(mul(regime(i + 1), K), regime(i))))
  // State h moves to the state that pushes a new regime onto h and forgets the oldest.
  const from = expandDims(arange(H), 1)
  const to = arange(H)
  const moves = take(logP, add(mul(mod(from, K), K), mod(to, K)))
  const allowed = equal(floor(div(to, K)), mod(from, K ** depth))
  return {
    logInitial: toFlat(logInitial),
    logTransition: toArray(where(allowed, moves, Number.NEGATIVE_INFINITY)) as number[][],
    logEmission: toArray(logEmission) as number[][],
  }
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
  const { history, K, regimes } = layout
  const H = history.length
  const depth = (regimes.shape[1] ?? 1) - 1
  const chain = chainOf(layout, params)
  const regime = (i: number): Value => reshape(sliceAxis(regimes, 1, i, i + 1), [H])
  // The expected number of moves from the regime back to the regime ahead, with a weight on each state.
  const movesOf = (weight: Value, back: number, ahead: number): Value =>
    matmul(transpose(oneHot(regime(back), K)), mul(expandDims(weight, 1), oneHot(regime(ahead), K)))
  let fb: { logLikelihood: number; posteriors: number[][]; forward: number[][] }
  let moves: Value
  if (depth === 0) {
    const both = forwardBackward(chain)
    moves = both.pairwise.length === 0 ? zeros([K, K]) : sum(asTensor(both.pairwise, 'float64'), 0)
    fb = both
  } else {
    // The move into step t is part of its state, so the marginals carry the counts.
    fb = forwardBackward(chain, { pairwise: false })
    const later = sliceAxis(asTensor(fb.posteriors, 'float64'), 0, 1, fb.posteriors.length)
    moves = movesOf(sum(later, 0), 1, 0)
  }
  // The state at the first step holds the moves before it.
  const start = asTensor(fb.posteriors[0] ?? [], 'float64')
  for (let i = 0; i < depth; i++) moves = add(moves, movesOf(start, i + 1, i))
  const first = matmul(start, oneHot(regime(depth), K))
  return {
    params,
    logLikelihood: fb.logLikelihood,
    smoothed: fb.posteriors,
    filtered: fb.forward,
    moves: toArray(moves) as number[][],
    first: toFlat(first),
  }
}

/** The gradient of the log prior of the first regime through the stationary distribution: `P[i][j] pi[i] (v[j] - (P v)[i])`. */
function startPull(transition: number[][], first: number[]): number[][] {
  const pi = stationaryOf(transition)
  // d pi = pi dP (I - P + 1)^-1, so the pull of each move is pi times the solution of this system.
  const system = transition.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - v + 1))
  const v = toFlat(
    solve(
      system,
      first.map((g, k) => g / Math.max(pi[k] ?? 0, 1e-300)),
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
  const yColumn = expandDims(layout.y, 1)
  const R = residuals(layout, evaluation.params)
  const gR = mul(gamma, R)
  const gY = mul(gamma, yColumn)
  return {
    gamma,
    /** The expected number of steps in each state `[H]`. */
    count: sum(gamma, 0),
    /** Sums of the errors and of their squares `[H]`. */
    errors: sum(gR, 0),
    squares: sum(mul(gR, R), 0),
    /** Lags times errors `[d, H]`. */
    lagErrors: matmul(lagsT, gR),
    /** Sums of y `[H]`, of the lags `[d, H]`, of lags times y `[d, H]` and of the products of the lags `[d d, H]`. */
    y: sum(gY, 0),
    lags: matmul(lagsT, gamma),
    lagY: matmul(lagsT, gY),
    products: matmul(transpose(layout.outer), gamma),
  }
}

/** The gradient of the log likelihood with respect to the vector of {@link encode}, by Fisher's identity. */
export function gradientOf(layout: Layout, evaluation: Evaluation): number[] {
  const { K, p, centred, switching, regimes, now } = layout
  const { params, moves, first } = evaluation
  const H = layout.history.length
  const sums = weighted(layout, evaluation)
  const transition = asTensor(params.transition, 'float64')
  const pull = asTensor(startPull(params.transition, first), 'float64')
  const flow = add(sub(asTensor(moves, 'float64'), mul(transition, sum(asTensor(moves, 'float64'), 1, true))), pull)
  const logits = reshape(sliceAxis(flow, 1, 0, K - 1), [K * (K - 1)])
  const variance = take(asTensor(params.variances, 'float64'), now)
  const error = div(sums.errors, variance)
  const groups = switching.coefficients ? K : 1
  let means = perRegime(error, now, K)
  let coefficients: Value = zeros([groups, p])
  if (p > 0) {
    const lagRegime = sliceAxis(regimes, 1, 1, p + 1)
    const lagged = centred ? take(asTensor(params.means, 'float64'), lagRegime) : zeros([H, p])
    const place = oneHot(switching.coefficients ? now : zeros([H]), groups)
    const lagError = div(transpose(sums.lagErrors), expandDims(variance, 1))
    coefficients = matmul(transpose(place), sub(lagError, mul(lagged, expandDims(error, 1))))
    if (centred) {
      const phi = take(asTensor(params.coefficients, 'float64'), now)
      means = sub(means, scatterAdd([K], reshape(lagRegime, [-1]), reshape(mul(phi, expandDims(error, 1)), [-1]), 0))
    }
  }
  const variances = perRegime(mul(0.5, sub(div(sums.squares, variance), sums.count)), now, K)
  return toFlat(
    concat([
      logits,
      switching.mean ? means : reshape(sum(means), [1]),
      reshape(coefficients, [groups * p]),
      switching.variance ? variances : reshape(sum(variances), [1]),
    ]),
  )
}

/** The transition matrix that maximises the expected log likelihood of the moves and of the stationary start. */
function transitionStep(moves: number[][], first: number[]): number[][] {
  const normalise = (row: number[]): number[] => {
    const total = row.reduce((a, b) => a + b, 0)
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

/** The least-squares solution of normal equations, with a ridge too small to matter. */
function normal(xx: Value, xy: Value): Value {
  const n = sizeOf(xy.shape)
  if (n === 0) return zeros([0])
  const scale = Math.max(item(max(abs(sum(mul(xx, eye(n)), 1)))), 1)
  return solve(add(xx, mul(eye(n), 1e-12 * scale)), xy)
}

/** The matrix with the blocks `[G, p, p]` along its diagonal. */
const blockDiagonal = (blocks: Value): Value => {
  const [groups = 1, p = 0] = blocks.shape
  return reshape(mul(reshape(blocks, [groups, p, 1, p]), reshape(eye(groups), [groups, 1, groups, 1])), [
    groups * p,
    groups * p,
  ])
}

/**
 * One M-step: the transitions from the expected moves; the means and coefficients by weighted least squares (together
 * for a regression, one after the other when the lags are taken about the means); the variances from the errors left.
 */
export function mstep(layout: Layout, evaluation: Evaluation): Switching {
  const { K, p, centred, switching, regimes, now } = layout
  const H = layout.history.length
  const before = evaluation.params
  const sums = weighted(layout, evaluation)
  const transition = transitionStep(evaluation.moves, evaluation.first)
  const groups = switching.coefficients ? K : 1
  const na = switching.mean ? K : 1
  const variance = take(asTensor(before.variances, 'float64'), now)
  const weight = div(sums.count, variance)
  const slotOf = (regime: Value): Value => (switching.mean ? regime : zeros(regime.shape))
  const place = oneHot(switching.coefficients ? now : zeros([H]), groups)
  const spread = (x: Value): Value => broadcastTo(x, [K])
  let means: Value
  let coefficients: Value
  if (centred && p > 0) {
    // The means, given the coefficients: a state predicts mean[now] less the coefficients times the means of its lags.
    const lagRegime = sliceAxis(regimes, 1, 1, p + 1)
    const phi = take(asTensor(before.coefficients, 'float64'), now)
    const lags = transpose(sums.lags)
    const A = sub(oneHot(slotOf(now), na), sum(mul(expandDims(phi, 2), oneHot(slotOf(lagRegime), na)), 1))
    const target = sub(sums.y, sum(mul(phi, lags), 1))
    const xx = matmul(transpose(A), mul(expandDims(weight, 1), A))
    means = spread(normal(xx, matmul(transpose(A), div(target, variance))))
    // The coefficients, given the means.
    const mu = take(means, now)
    const M = take(means, lagRegime)
    const rhs = sub(
      sub(transpose(sums.lagY), mul(expandDims(mu, 1), lags)),
      mul(M, expandDims(sub(sums.y, mul(mu, sums.count)), 1)),
    )
    const lagTimesMean = mul(expandDims(lags, 2), expandDims(M, 1))
    const meanTimesMean = mul(mul(expandDims(M, 2), expandDims(M, 1)), reshape(sums.count, [H, 1, 1]))
    const product = add(
      sub(sub(reshape(transpose(sums.products), [H, p, p]), lagTimesMean), swapaxes(lagTimesMean, 1, 2)),
      meanTimesMean,
    )
    const blocks = reshape(matmul(transpose(place), reshape(div(product, reshape(variance, [H, 1, 1])), [H, p * p])), [
      groups,
      p,
      p,
    ])
    const xy = reshape(matmul(transpose(place), div(rhs, expandDims(variance, 1))), [groups * p])
    coefficients = broadcastTo(reshape(normal(blockDiagonal(blocks), xy), [groups, p]), [K, p])
  } else {
    // Means and coefficients together: a regression on the slot of the mean and the lags placed in the slot of the group.
    const A = oneHot(slotOf(now), na)
    const AtA = matmul(transpose(A), mul(expandDims(weight, 1), A))
    const AtY = matmul(transpose(A), div(sums.y, variance))
    if (p === 0) {
      means = spread(normal(AtA, AtY))
      coefficients = zeros([K, 0])
    } else {
      const placed = (x: Value): Value => reshape(mul(expandDims(place, 2), expandDims(x, 1)), [H, groups * p])
      const across = matmul(transpose(A), placed(div(transpose(sums.lags), expandDims(variance, 1))))
      const productsOver = div(reshape(transpose(sums.products), [H, p, p]), reshape(variance, [H, 1, 1]))
      const blocks = reshape(matmul(transpose(place), reshape(productsOver, [H, p * p])), [groups, p, p])
      const xx = concat([concat([AtA, across], 1), concat([transpose(across), blockDiagonal(blocks)], 1)], 0)
      const xy = concat([AtY, sum(placed(div(transpose(sums.lagY), expandDims(variance, 1))), 0)], 0)
      const solved = normal(xx, xy)
      means = spread(sliceAxis(solved, 0, 0, na))
      coefficients = broadcastTo(reshape(sliceAxis(solved, 0, na, na + groups * p), [groups, p]), [K, p])
    }
  }
  const after = {
    transition,
    means: toFlat(means),
    coefficients: toArray(coefficients) as number[][],
    variances: before.variances,
  }
  const squares = sum(mul(sums.gamma, square(residuals(layout, after))), 0)
  const byRegime = perRegime(squares, now, K)
  const steps = perRegime(sums.count, now, K)
  const spreadOver = switching.variance
    ? div(byRegime, where(equal(steps, 0), 1, steps))
    : reshape(div(sum(byRegime), layout.T), [1])
  return { ...after, variances: toFlat(maximum(spread(spreadOver), layout.floor)) }
}

/**
 * Where a fit starts: one autoregression fitted to everything, the regimes' means spread over the quantiles of what it
 * leaves (or their variances spread about its error variance), each regime likely to go on.
 */
export function startOf(layout: Layout): Switching {
  const { K, p, centred, switching, T, y } = layout
  let intercept = item(mean(y))
  let phi: Value = zeros([p])
  let errors: Value = sub(y, intercept)
  if (p > 0) {
    const X = concat([ones([T, 1]), layout.lags], 1)
    const solved = lstsq(X, y)
    intercept = item(sliceAxis(solved, 0, 0, 1))
    phi = sliceAxis(solved, 0, 1, p + 1)
    errors = sub(y, matmul(X, solved))
  }
  const variance = Math.max(item(mean(square(errors))), layout.floor)
  const centre = centred ? item(mean(y)) : intercept
  const levels = div(add(arange(K), 0.5), K)
  const quantiles = switching.mean ? quantile(centred ? y : errors, toFlat(levels)) : full([K], 0)
  const means = switching.mean ? (centred ? quantiles : add(quantiles, intercept)) : full([K], centre)
  const factor = switching.mean ? 2 : 5
  const stay = 0.9 - 0.1 / (K - 1)
  const variances = switching.variance ? mul(pow(factor, sub(arange(K), (K - 1) / 2)), variance) : full([K], variance)
  return {
    transition: toArray(add(mul(eye(K), stay), 0.1 / (K - 1))) as number[][],
    means: toFlat(means),
    coefficients: toArray(broadcastTo(reshape(phi, [1, p]), [K, p])) as number[][],
    variances: toFlat(variances),
  }
}

/** The order the regimes are named in: by mean, or by variance or first coefficient where the means are shared. */
export function orderOf(layout: Layout, params: Switching): number[] {
  const { switching } = layout
  const key = switching.mean
    ? params.means
    : switching.variance
      ? params.variances
      : params.coefficients.map((row) => row[0] ?? 0)
  return toFlat(argsort(asTensor(key, 'float64')))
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
  const regimes = matmul(asTensor(states, 'float64'), oneHot(layout.now, layout.K))
  return toArray(take(regimes, order, 1)) as number[][]
}

/**
 * The exact mean and variance of each of the next `horizon` values, and the probabilities of the regimes there: the
 * first two moments of a jump linear system, carried one step at a time for every regime together.
 */
export function ahead(
  layout: Layout,
  params: Switching,
  series: TensorLike,
  last: TensorLike,
  horizon: number,
): { readonly mean: number[]; readonly variance: number[]; readonly probabilities: number[][] } {
  const { K, p, centred, regimes, now } = layout
  const H = layout.history.length
  const s = asTensor(series, 'float64')
  const d = Math.max(p, 1)
  const means = asTensor(params.means, 'float64')
  const P = asTensor(params.transition, 'float64')
  const variance = asTensor(params.variances, 'float64')
  // The lags are taken about the means, or the means are constants added to every step.
  const offset = centred ? means : zeros([K])
  const constant = centred ? zeros([K]) : means
  const f = asTensor(last, 'float64')
  const inRegime = oneHot(now, K)
  // The newest d values, newest first, less the mean of the regime each was in, for every state `[H, d]`.
  const back = centred ? take(means, sliceAxis(regimes, 1, 0, d)) : zeros([H, d])
  const recent = p === 0 ? zeros([H, d]) : sub(expandDims(take(s, sub(sizeOf(s.shape) - 1, arange(d))), 0), back)
  const z = reshape(recent, [H, d, 1])
  let weight = matmul(f, inRegime)
  let first = reshape(matmul(transpose(inRegime), mul(expandDims(f, 1), recent)), [K, d, 1])
  const zz = reshape(mul(reshape(f, [H, 1, 1]), matmul(z, transpose(z, [0, 2, 1]))), [H, d * d])
  let second = reshape(matmul(transpose(inRegime), zz), [K, d, d])
  // The companion matrix of each regime and the unit vector of the newest value.
  const e = sliceAxis(eye(d), 1, 0, 1)
  const shift = cast(equal(expandDims(arange(d), 1), add(arange(d), 1)), 'float64')
  const phi = p === 0 ? zeros([K, d]) : asTensor(params.coefficients, 'float64')
  const companion = add(shift, matmul(e, reshape(phi, [K, 1, d])))
  const companionT = swapaxes(companion, 1, 2)
  const ee = matmul(e, transpose(e))
  const into = (x: Value, shape: number[]): Value => reshape(matmul(transpose(P), reshape(x, [K, -1])), shape)
  const meanOut: number[] = []
  const varianceOut: number[] = []
  const probabilities: number[][] = []
  for (let step = 0; step < horizon; step++) {
    const nextWeight = matmul(weight, P)
    const moved = matmul(companion, into(first, [K, d, 1]))
    const cross = mul(reshape(constant, [K, 1, 1]), matmul(moved, transpose(e)))
    const noise = reshape(mul(nextWeight, add(square(constant), variance)), [K, 1, 1])
    const nextSecond = add(
      add(matmul(matmul(companion, into(second, [K, d, d])), companionT), add(cross, swapaxes(cross, 1, 2))),
      mul(noise, ee),
    )
    first = add(moved, mul(reshape(mul(constant, nextWeight), [K, 1, 1]), e))
    second = nextSecond
    weight = nextWeight
    const a = reshape(sliceAxis(reshape(first, [K, d]), 1, 0, 1), [K])
    const b = reshape(sliceAxis(reshape(second, [K, d * d]), 1, 0, 1), [K])
    const m1 = item(sum(add(a, mul(offset, weight))))
    const m2 = item(sum(add(add(b, mul(mul(2, offset), a)), mul(square(offset), weight))))
    meanOut.push(m1)
    varianceOut.push(Math.max(m2 - m1 * m1, 0))
    probabilities.push(toFlat(weight))
  }
  return { mean: meanOut, variance: varianceOut, probabilities }
}
