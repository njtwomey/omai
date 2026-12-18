/**
 * Private to the survival domain: the subjects of a Cox sample in (stratum, time) order with the index tables of the
 * risk sets and tied event groups, and the partial log-likelihood computed from scores in that order in differentiable
 * tensor operations. `coxProblem` (scores linear in the covariates) and `coxLoss` (arbitrary scores) share it.
 *
 * A row may be at risk over `(entry, time]` only (late entry, or one interval of a start-stop record whose covariates
 * changed). A risk set at `t` is then the rows with `time >= t` less those with `entry >= t`: both are tails of a
 * sorted order, so two cumulative sums still give every risk set.
 */

import { ranksOf } from '../stats/index.ts'
import {
  add,
  argsort,
  cast,
  concat,
  cumsum,
  div,
  equal,
  exp,
  fromStorage,
  greaterEqual,
  item,
  log,
  logicalAnd,
  max,
  maximum,
  minimum,
  mul,
  reshape,
  searchsorted,
  sliceAxis,
  stopGradient,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import type { SurvivalSample } from './data.ts'

/** How tied event times are handled: Efron's approximation (default) or Breslow's. */
export type CoxTies = 'efron' | 'breslow'

/** The baseline cumulative hazard of one stratum (Breslow's estimator at scores zero). */
export interface BaselineHazard {
  readonly stratum: number
  readonly time: readonly number[]
  readonly cumulativeHazard: readonly number[]
}

/** What the plan is built from: the sample, the strata and the covariates (none for a loss on given scores). */
export interface CoxPlanInput {
  readonly sample: SurvivalSample
  readonly x: Float64Array
  readonly p: number
  readonly strata: Float64Array
  /** When each row enters the risk set, at risk over `(entry, time]`; omitted: every row from the start. */
  readonly entry?: Float64Array | undefined
}

/** The tables of late entry: the rows again in (stratum, entry) order, and where each risk set's latecomers begin. */
export interface LateEntry {
  /** The entry time of the row at each sorted (time-ordered) position. */
  readonly entry: Float64Array
  /** Sorted positions in (stratum, entry) order; a stratum occupies the same range as in the time order. */
  readonly order: Int32Array
  /** Per tied event-time group: the first index of `order` whose row had not yet entered (`entry >= t`). */
  readonly groupFrom: Int32Array
  /**
   * Per sorted row, the event-time groups of its stratum with time up to its entry (the risk sets it was not yet in) as
   * the range `lostFrom..lostTo` of the groups, empty (both 0) when there is none.
   */
  readonly lostFrom: Int32Array
  readonly lostTo: Int32Array
}

/** The subjects in (stratum, time) order and the index tables the partial likelihood is computed from. */
export interface CoxPlan {
  readonly n: number
  readonly p: number
  /** Subject at each sorted position. */
  readonly order: Int32Array
  /** The observed time and the stratum at each sorted position. */
  readonly time: Float64Array
  readonly stratum: Float64Array
  readonly x: Float64Array
  readonly event: Float64Array
  /** Per tied event-time group: first sorted position, one past the last, and one past the last of its stratum. */
  readonly groupStart: Int32Array
  readonly groupEnd: Int32Array
  readonly stratumEnd: Int32Array
  readonly groupEvents: Float64Array
  readonly groupTime: Float64Array
  readonly groupStratum: Float64Array
  /** Per event slot (a group's k-th event): its group and Efron's fraction `k / d` (Breslow uses 0 throughout). */
  readonly slotGroup: Int32Array
  readonly slotFraction: Float64Array
  /** Present when rows enter late. */
  readonly late?: LateEntry
}

export function planOf(data: CoxPlanInput): CoxPlan {
  const { sample, strata, p } = data
  const n = sample.n
  const order = Int32Array.from(
    Array.from({ length: n }, (_, i) => i).sort(
      (a, b) => (strata[a] ?? 0) - (strata[b] ?? 0) || (sample.time[a] ?? 0) - (sample.time[b] ?? 0),
    ),
  )
  const x = new Float64Array(n * p)
  const event = new Float64Array(n)
  for (let k = 0; k < n; k++) {
    const i = order[k] ?? 0
    event[k] = sample.event[i] ?? 0
    for (let j = 0; j < p; j++) x[k * p + j] = data.x[i * p + j] ?? 0
  }
  const stratumEndAt = new Int32Array(n)
  for (let k = n - 1; k >= 0; k--) {
    const next = k + 1 < n && (strata[order[k + 1] ?? 0] ?? 0) === (strata[order[k] ?? 0] ?? 0)
    stratumEndAt[k] = next ? (stratumEndAt[k + 1] ?? n) : k + 1
  }
  const gs: number[] = []
  const ge: number[] = []
  const se: number[] = []
  const gd: number[] = []
  const gt: number[] = []
  const gst: number[] = []
  const slotGroup: number[] = []
  const slotFraction: number[] = []
  let k = 0
  while (k < n) {
    let end = k
    let d = 0
    const t = sample.time[order[k] ?? 0] ?? 0
    const st = strata[order[k] ?? 0] ?? 0
    while (end < n && (sample.time[order[end] ?? 0] ?? 0) === t && (strata[order[end] ?? 0] ?? 0) === st) {
      d += event[end] ?? 0
      end++
    }
    if (d > 0) {
      const g = gs.length
      gs.push(k)
      ge.push(end)
      se.push(stratumEndAt[k] ?? n)
      gd.push(d)
      gt.push(t)
      gst.push(st)
      for (let s = 0; s < d; s++) {
        slotGroup.push(g)
        slotFraction.push(s / d)
      }
    }
    k = end
  }
  const time = Float64Array.from(order, (i) => sample.time[i] ?? 0)
  const stratum = Float64Array.from(order, (i) => strata[i] ?? 0)
  const late = data.entry === undefined ? undefined : lateEntryOf(data.entry, order, stratum, gs, gt, se)
  return {
    n,
    p,
    order,
    time,
    stratum,
    x,
    event,
    groupStart: Int32Array.from(gs),
    groupEnd: Int32Array.from(ge),
    stratumEnd: Int32Array.from(se),
    groupEvents: Float64Array.from(gd),
    groupTime: Float64Array.from(gt),
    groupStratum: Float64Array.from(gst),
    slotGroup: Int32Array.from(slotGroup),
    slotFraction: Float64Array.from(slotFraction),
    ...(late === undefined ? {} : { late }),
  }
}

/** The (stratum, entry) order of the rows and, per event-time group, where the rows not yet entered begin. */
function lateEntryOf(
  entryOfSubject: Float64Array,
  order: Int32Array,
  stratum: Float64Array,
  groupStart: readonly number[],
  groupTime: readonly number[],
  stratumEnd: readonly number[],
): LateEntry {
  const entry = Float64Array.from(order, (i) => entryOfSubject[i] ?? 0)
  const n = order.length
  const groups = groupTime.length
  const strata = fromStorage(stratum, [n], 'float64')
  const entries = fromStorage(entry, [n], 'float64')
  // The rows in (stratum, entry) order: a stable sort by entry, then a stable sort of that by stratum.
  const byEntryFirst = argsort(entries)
  const byEntry = take(byEntryFirst, argsort(take(strata, byEntryFirst))) as Tensor<'int32'>
  // A (stratum, time) pair as one number that sorts like the pair: where the stratum starts among the rows, times the
  // number of distinct times and entries, plus the rank of the time or entry among them.
  const own = take(strata, tensor([...groupStart], { dtype: 'int32' }))
  const ranks = ranksOf(concat([entries, tensor([...groupTime])]), 'dense')
  const width = item(max(ranks)) + 1
  const key = (stratumOf: Tensor, rank: Tensor): Tensor =>
    add(mul(cast(searchsorted(strata, stratumOf), 'float64'), width), rank) as Tensor
  const rowKey = key(strata, sliceAxis(ranks, 0, 0, n) as Tensor)
  const groupKey = key(own as Tensor, sliceAxis(ranks, 0, n, n + groups) as Tensor)
  // Per group, the rows with a smaller (stratum, entry) have entered: all of the earlier strata and those of its own
  // with an earlier entry, but no more than its own stratum holds.
  const groupFrom = minimum(
    searchsorted(take(rowKey, byEntry), groupKey, 'left'),
    tensor([...stratumEnd], { dtype: 'int32' }),
  ) as Tensor<'int32'>
  // Per row, the groups of its stratum with time up to its entry, the last of which is the one it missed.
  let lostFrom = zeros([n], { dtype: 'int32' }) as Tensor<'int32'>
  let lostTo = lostFrom
  if (groups > 0) {
    const last = sub(searchsorted(groupKey, rowKey, 'right'), 1)
    const at = maximum(last, 0)
    const missed = logicalAnd(greaterEqual(last, 0), equal(take(own, at), strata))
    lostFrom = where(missed, take(searchsorted(own, own), at), 0) as Tensor<'int32'>
    lostTo = where(missed, add(last, 1), 0) as Tensor<'int32'>
  }
  return { entry, order: byEntry.data, groupFrom: groupFrom.data, lostFrom: lostFrom.data, lostTo: lostTo.data }
}

/**
 * The covariates' mean over the risk set of every event-time group, weighted by the risk scores `e` (in the plan's
 * order), row-major `groups x p`: what a subject who failed there is compared with.
 */
export function riskSetMeans(plan: CoxPlan, e: Float64Array): Float64Array {
  const { n, p } = plan
  const weights = fromStorage(e, [n], 'float64')
  const covariates = fromStorage(plan.x, [n, p], 'float64')
  // The totals of the weights, and of the weighted covariates, from each sorted position on (one more row of zeros).
  const tails = (rows: Tensor<'int32'> | undefined): { sum: Tensor; weighted: Tensor } => {
    const w = rows === undefined ? weights : take(weights, rows)
    const x = rows === undefined ? covariates : take(covariates, rows, 0)
    return {
      sum: concat([cumsum(w, 0, true), zeros([1])], 0) as Tensor,
      weighted: concat([cumsum(mul(reshape(w, [n, 1]), x), 0, true), zeros([1, p])], 0) as Tensor,
    }
  }
  const all = tails(undefined)
  const late = plan.late
  const waiting = late === undefined ? undefined : tails(fromStorage(late.order, [n], 'int32'))
  const start = fromStorage(plan.groupStart, [plan.groupStart.length], 'int32')
  const stop = fromStorage(plan.stratumEnd, [plan.stratumEnd.length], 'int32')
  const from = late === undefined ? stop : fromStorage(late.groupFrom, [late.groupFrom.length], 'int32')
  let risk = sub(take(all.sum, start), take(all.sum, stop))
  let total = sub(take(all.weighted, start, 0), take(all.weighted, stop, 0))
  if (waiting !== undefined) {
    risk = sub(risk, sub(take(waiting.sum, from), take(waiting.sum, stop)))
    total = sub(total, sub(take(waiting.weighted, from, 0), take(waiting.weighted, stop, 0)))
  }
  return (div(total, reshape(risk, [-1, 1])) as Tensor<'float64'>).data
}

/**
 * The partial log-likelihood of scores given in the plan's sorted order, `sum_i delta_i eta_i - sum_slots log(R_t - (k /
 * d_t) D_t)` (see `coxProblem`); a reverse cumulative sum gives every risk set's total in one pass. The scores are
 * shifted by their maximum (without gradient) so the exponentials cannot overflow.
 */
export function coxLogLikelihoodKernel(plan: CoxPlan, ties: CoxTies): (eta: Value) => Value {
  const delta = tensor(Array.from(plan.event))
  const zero = tensor([0])
  const riskStart = Array.from(plan.groupStart)
  const stratumEnd = Array.from(plan.stratumEnd)
  const groupStart = Array.from(plan.groupStart)
  const groupEnd = Array.from(plan.groupEnd)
  const slotGroup = Array.from(plan.slotGroup)
  const fraction = tensor(Array.from(plan.slotFraction, (f) => (ties === 'efron' ? f : 0)))
  const late =
    plan.late === undefined ? undefined : { order: Array.from(plan.late.order), from: Array.from(plan.late.groupFrom) }
  return (eta) => {
    const shift = stopGradient(max(eta))
    const e = exp(sub(eta, shift))
    const reverse = concat([cumsum(e, 0, true), zero], 0)
    let risk = sub(take(reverse, riskStart), take(reverse, stratumEnd))
    if (late !== undefined) {
      // Less the rows of the stratum that had not yet entered.
      const waiting = concat([cumsum(take(e, late.order), 0, true), zero], 0)
      risk = sub(risk, sub(take(waiting, late.from), take(waiting, stratumEnd)))
    }
    const forward = concat([zero, cumsum(mul(e, delta), 0)], 0)
    const tied = sub(take(forward, groupEnd), take(forward, groupStart))
    const denominator = sub(take(risk, slotGroup), mul(take(tied, slotGroup), fraction))
    return sub(sum(mul(delta, sub(eta, shift))), sum(log(denominator)))
  }
}

/** The partial log-likelihood and its derivatives in the scores, as {@link coxWorking} returns them. */
export interface CoxWorking {
  readonly logLikelihood: number
  /** The score: the derivative of the log-likelihood in each (sorted) risk score. */
  readonly gradient: Float64Array
  /** Minus the diagonal of the Hessian in the scores, non-negative. */
  readonly weight: Float64Array
}

/**
 * The partial log-likelihood with Breslow's ties and its first and diagonal second derivatives in the scores, for scores
 * in the plan's sorted order: with `R_g` the risk-set total of event group `g` of `d_g` events, the score of subject `k`
 * is `delta_k - e_k A_k` and the diagonal of minus the Hessian `e_k A_k - e_k^2 B_k`, where `A_k` and `B_k` sum
 * `d_g / R_g` and `d_g / R_g^2` over the groups of its stratum with time up to its own. Written in plain loops (one
 * pass, no autodiff) for the penalised path and the boosting losses.
 */
export function coxWorking(plan: CoxPlan, eta: ArrayLike<number>): CoxWorking {
  const n = plan.n
  let shift = Number.NEGATIVE_INFINITY
  for (let k = 0; k < n; k++) shift = Math.max(shift, eta[k] ?? 0)
  const e = new Float64Array(n)
  for (let k = 0; k < n; k++) e[k] = Math.exp((eta[k] ?? 0) - shift)
  const reverse = new Float64Array(n + 1)
  for (let k = n - 1; k >= 0; k--) reverse[k] = (reverse[k + 1] ?? 0) + (e[k] ?? 0)
  const groups = plan.groupStart.length
  const risk = new Float64Array(groups)
  let logLikelihood = 0
  for (let k = 0; k < n; k++) logLikelihood += (plan.event[k] ?? 0) * (eta[k] ?? 0)
  const late = plan.late
  // The rows that had not yet entered, summed from each position of their order on.
  const waiting =
    late === undefined
      ? undefined
      : (
          concat([
            cumsum(take(fromStorage(e, [n], 'float64'), fromStorage(late.order, [n], 'int32')), 0, true),
            zeros([1]),
          ]) as Tensor<'float64'>
        ).data
  for (let g = 0; g < groups; g++) {
    risk[g] = (reverse[plan.groupStart[g] ?? 0] ?? 0) - (reverse[plan.stratumEnd[g] ?? 0] ?? 0)
    if (late !== undefined && waiting !== undefined)
      risk[g] =
        (risk[g] as number) -
        ((waiting[late.groupFrom[g] as number] ?? 0) - (waiting[plan.stratumEnd[g] as number] ?? 0))
    logLikelihood -= (plan.groupEvents[g] ?? 0) * (Math.log(risk[g] ?? 1) + shift)
  }
  const gradient = new Float64Array(n)
  const weight = new Float64Array(n)
  let a = 0
  let b = 0
  let g = 0
  let current = Number.NaN
  for (let k = 0; k < n; k++) {
    if (plan.stratum[k] !== current) {
      current = plan.stratum[k] ?? 0
      a = 0
      b = 0
    }
    while (g < groups && plan.groupStratum[g] === current && (plan.groupTime[g] ?? 0) <= (plan.time[k] ?? 0)) {
      const r = risk[g] ?? 1
      a += (plan.groupEvents[g] ?? 0) / r
      b += (plan.groupEvents[g] ?? 0) / (r * r)
      g++
    }
    const ek = e[k] ?? 0
    gradient[k] = (plan.event[k] ?? 0) - ek * a
    weight[k] = ek * a - ek * ek * b
  }
  if (plan.late !== undefined && groups > 0) {
    // A row that entered late was in none of the risk sets at or before its entry: take those terms back. The sums of
    // d / R and d / R^2 over the groups of a stratum up to and including each group are cumulative sums less those of
    // the strata before.
    const d = fromStorage(plan.groupEvents, [groups], 'float64')
    const r = fromStorage(risk, [groups], 'float64')
    const lostFrom = fromStorage(plan.late.lostFrom, [n], 'int32')
    const lostTo = fromStorage(plan.late.lostTo, [n], 'int32')
    const lost = (terms: Tensor): Tensor => {
      const running = concat([zeros([1]), cumsum(terms, 0)], 0)
      return sub(take(running, lostTo), take(running, lostFrom)) as Tensor
    }
    const lostA = lost(div(d, r) as Tensor)
    const lostB = lost(div(d, mul(r, r)) as Tensor)
    const ek = fromStorage(e, [n], 'float64')
    return {
      logLikelihood,
      gradient: (add(fromStorage(gradient, [n], 'float64'), mul(ek, lostA)) as Tensor<'float64'>).data,
      weight: (
        sub(fromStorage(weight, [n], 'float64'), sub(mul(ek, lostA), mul(mul(ek, ek), lostB))) as Tensor<'float64'>
      ).data,
    }
  }
  return { logLikelihood, gradient, weight }
}
