/**
 * The Cox partial likelihood as a loss on scores: `coxLoss` takes the risk scores `eta_i = f(x_i)` themselves (from a
 * boosted ensemble's current predictions, a neural network, any model) rather than coefficients of a linear predictor,
 * and returns the negative partial log-likelihood per event, differentiable in the scores. `coxLossObjective` is its
 * form for `nn.fit` (a function of predictions and a `[time, event]` target), and `breslowBaseline` is the baseline
 * cumulative hazard at given scores, which turns scores into survival curves. They share the risk-set tables of
 * `coxProblem`, so with linear scores the loss is `coxProblem`'s objective up to the factor `n / events`.
 */

import { OmaiError } from '../base/index.ts'
import { asTensor, flatten, mul, sum, type TensorLike, take, toFlat, type Value } from '../tensor/index.ts'
import { type BaselineHazard, type CoxPlan, type CoxTies, coxLogLikelihoodKernel, planOf } from './_cox-plan.ts'
import { survivalSample } from './data.ts'

export type { CoxPlan } from './_cox-plan.ts'

/** The sort order and risk-set tables of a sample: what {@link coxLoss} needs besides the scores. */
export interface CoxLossPlan {
  /** Subjects in the sample. */
  readonly n: number
  /** Events in the sample (the loss is divided by it). */
  readonly events: number
  /** Subject at each position in (stratum, time) order. */
  readonly order: readonly number[]
  /** The index tables of the risk sets and tied event groups. */
  readonly tables: CoxPlan
}

/** Options of {@link coxLoss}. */
export interface CoxLossOptions {
  /** Tied event times: `'efron'` (default, as `coxPh`) or `'breslow'`. */
  readonly ties?: CoxTies
}

const noCovariates = new Float64Array(0)

/**
 * Sort a sample and build the risk-set tables that {@link coxLoss} reads: the plan depends on the times, events and
 * strata only, so one plan serves every evaluation of the loss on the same subjects.
 *
 * @param time - Observed times.
 * @param event - Event indicators (omitted: all events).
 * @param options - `strata`: a baseline hazard for each value (default one stratum).
 * @returns The plan.
 * @throws OmaiError with code `value` when there is no event, and `shape` when the strata do not match the times.
 * @example
 * ```ts
 * import { coxLossPlan } from 'omai-engine/survival'
 * const plan = coxLossPlan([3, 1, 2], [1, 0, 1])
 * plan.order // => [1, 2, 0]
 * plan.events // => 2
 * ```
 */
export function coxLossPlan(
  time: TensorLike,
  event?: TensorLike,
  options: { readonly strata?: TensorLike } = {},
): CoxLossPlan {
  const sample = survivalSample(time, event, 'coxLossPlan')
  const strata =
    options.strata === undefined ? new Float64Array(sample.n) : Float64Array.from(toFlat(asTensor(options.strata)))
  if (strata.length !== sample.n)
    throw new OmaiError('shape', `coxLossPlan: ${strata.length} strata for ${sample.n} subjects`)
  const tables = planOf({ sample, x: noCovariates, p: 0, strata })
  if (tables.slotGroup.length === 0) throw new OmaiError('value', 'coxLossPlan: needs at least one event')
  return { n: sample.n, events: tables.slotGroup.length, order: Array.from(tables.order), tables }
}

const kernels = new WeakMap<CoxLossPlan, Map<CoxTies, (eta: Value) => Value>>()

function kernelOf(plan: CoxLossPlan, ties: CoxTies): (eta: Value) => Value {
  let byTies = kernels.get(plan)
  if (byTies === undefined) {
    byTies = new Map()
    kernels.set(plan, byTies)
  }
  let kernel = byTies.get(ties)
  if (kernel === undefined) {
    kernel = coxLogLikelihoodKernel(plan.tables, ties)
    byTies.set(ties, kernel)
  }
  return kernel
}

/**
 * The negative Cox partial log-likelihood per event of risk scores, `-(1/D) (sum_i delta_i eta_i - sum_slots log(R_t -
 * (k / d_t) D_t))`, where `R_t` is the sum of `exp(eta)` over the risk set at `t`, `D_t` the sum over the `d_t` events
 * tied at `t` and `k = 0 .. d_t - 1` (Efron; Breslow takes `k = 0`). The scores are an ordinary differentiable value,
 * so `grad` of the loss in the scores is what a gradient-boosted ensemble fits its next tree to, and a network's weights
 * receive it through autodiff. A score vector of any shift gives the same value.
 *
 * @param eta - One risk score per subject, in the order the plan was built from (higher: earlier failure).
 * @param plan - The plan from {@link coxLossPlan}.
 * @param options - `ties` (default `'efron'`).
 * @returns The scalar loss.
 * @throws OmaiError with code `shape` when the number of scores is not the number of subjects.
 * @index function Cox partial-likelihood loss of risk scores, differentiable in them.
 * @example
 * ```ts
 * import { coxLoss, coxLossPlan } from 'omai-engine/survival'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const plan = coxLossPlan([1, 2, 3], [1, 1, 1])
 * toFlat(coxLoss(tensor([0, 0, 0]), plan))[0]?.toFixed(4) // => '0.5973'
 * ```
 */
export function coxLoss(eta: Value, plan: CoxLossPlan, options: CoxLossOptions = {}): Value {
  const flat = flatten(eta)
  const n = flat.shape[0] ?? 0
  if (n !== plan.n) throw new OmaiError('shape', `coxLoss: ${n} scores for ${plan.n} subjects`)
  const logLik = kernelOf(plan, options.ties ?? 'efron')(take(flat, plan.order))
  return mul(logLik, -1 / plan.events)
}

/**
 * The Cox loss as a training objective for `nn.fit`: a function of the network's scores and a target of two columns,
 * `[time, event]`, with the plan (and its risk sets) built from the minibatch each call, so the risk sets are those of the
 * batch (the usual DeepSurv training). A batch without an event has no partial likelihood and gives 0.
 *
 * @param options - `ties` (default `'efron'`).
 * @returns A loss of (prediction `[n]` or `[n, 1]`, target `[n, 2]`).
 * @throws OmaiError with code `shape` when the target does not have two columns.
 * @example
 * ```ts
 * import { coxLossObjective } from 'omai-engine/survival'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const loss = coxLossObjective()
 * toFlat(loss(tensor([[0], [0], [0]]), tensor([[1, 1], [2, 1], [3, 1]])))[0]?.toFixed(4) // => '0.5973'
 * ```
 */
export function coxLossObjective(options: CoxLossOptions = {}): (prediction: Value, target: Value) => Value {
  return (prediction, target) => {
    const t = toFlat(target)
    if (t.length % 2 !== 0)
      throw new OmaiError('shape', 'coxLossObjective: the target needs two columns, time and event')
    const time = t.filter((_, i) => i % 2 === 0)
    const event = t.filter((_, i) => i % 2 === 1)
    if (!event.some((v) => v === 1)) return mul(sum(flatten(prediction)), 0)
    return coxLoss(prediction, coxLossPlan(time, event), options)
  }
}

/**
 * Breslow's estimator of the baseline cumulative hazard at given scores, `H0(t) = sum_{t_j <= t} d_j / sum_{R(t_j)}
 * exp(eta)` at the distinct event times of each stratum; the survival of a subject with score `eta` is
 * `exp(-H0(t) exp(eta))`. `coxPh` computes its baseline with it at the linear predictor.
 *
 * @param eta - One score per subject.
 * @param time - Observed times.
 * @param event - Event indicators (omitted: all events).
 * @param options - `strata` (default one stratum).
 * @returns The baseline of each stratum, in increasing order of stratum.
 * @throws OmaiError with code `shape` when the lengths disagree.
 * @example
 * ```ts
 * import { breslowBaseline } from 'omai-engine/survival'
 * const baseline = breslowBaseline([0, 0, 0], [1, 2, 3], [1, 1, 0])
 * baseline[0]?.cumulativeHazard // => [0.333333, 0.833333]
 * ```
 */
export function breslowBaseline(
  eta: TensorLike,
  time: TensorLike,
  event?: TensorLike,
  options: { readonly strata?: TensorLike } = {},
): BaselineHazard[] {
  const sample = survivalSample(time, event, 'breslowBaseline')
  const score = toFlat(asTensor(eta))
  if (score.length !== sample.n)
    throw new OmaiError('shape', `breslowBaseline: ${score.length} scores for ${sample.n} subjects`)
  const strata =
    options.strata === undefined ? new Float64Array(sample.n) : Float64Array.from(toFlat(asTensor(options.strata)))
  if (strata.length !== sample.n)
    throw new OmaiError('shape', `breslowBaseline: ${strata.length} strata for ${sample.n} subjects`)
  const plan = planOf({ sample, x: noCovariates, p: 0, strata })
  const n = sample.n
  const shift = score.reduce((m, v) => Math.max(m, v), Number.NEGATIVE_INFINITY)
  const reverse = new Float64Array(n + 1)
  for (let k = n - 1; k >= 0; k--)
    reverse[k] = (reverse[k + 1] ?? 0) + Math.exp((score[plan.order[k] ?? 0] ?? 0) - shift)
  const out: BaselineHazard[] = []
  let current: { stratum: number; time: number[]; cum: number[] } | undefined
  let cumulative = 0
  for (let g = 0; g < plan.groupStart.length; g++) {
    const stratum = plan.groupStratum[g] ?? 0
    if (current === undefined || current.stratum !== stratum) {
      if (current !== undefined)
        out.push({ stratum: current.stratum, time: current.time, cumulativeHazard: current.cum })
      current = { stratum, time: [], cum: [] }
      cumulative = 0
    }
    const risk = (reverse[plan.groupStart[g] ?? 0] ?? 0) - (reverse[plan.stratumEnd[g] ?? 0] ?? 0)
    cumulative += ((plan.groupEvents[g] ?? 0) / risk) * Math.exp(-shift)
    current.time.push(plan.groupTime[g] ?? 0)
    current.cum.push(cumulative)
  }
  if (current !== undefined) out.push({ stratum: current.stratum, time: current.time, cumulativeHazard: current.cum })
  return out
}
