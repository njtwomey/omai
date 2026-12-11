/**
 * Private to the survival domain: the subjects of a Cox sample in (stratum, time) order with the index tables of the
 * risk sets and tied event groups, and the partial log-likelihood computed from scores in that order in differentiable
 * tensor operations. `coxProblem` (scores linear in the covariates) and `coxLoss` (arbitrary scores) share it.
 */

import {
  concat,
  cumsum,
  exp,
  log,
  max,
  mul,
  stopGradient,
  sub,
  sum,
  take,
  tensor,
  type Value,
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
  }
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
  return (eta) => {
    const shift = stopGradient(max(eta))
    const e = exp(sub(eta, shift))
    const reverse = concat([cumsum(e, 0, true), zero], 0)
    const risk = sub(take(reverse, riskStart), take(reverse, stratumEnd))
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
  for (let g = 0; g < groups; g++) {
    risk[g] = (reverse[plan.groupStart[g] ?? 0] ?? 0) - (reverse[plan.stratumEnd[g] ?? 0] ?? 0)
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
  return { logLikelihood, gradient, weight }
}
