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
  return {
    n,
    p,
    order,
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
