/**
 * Checking effect estimates on data they were not fitted to. An individual effect is never observed, so the checks
 * compare with the doubly robust score of each held-out unit (`effectScores`), which is unbiased for its effect on
 * average when the propensity or the outcome model is right: the best linear predictor of the scores from the
 * estimates (`calibrationTest`), the estimated effect in groups ordered by the estimates (`groupedEffects`), the gain
 * from treating the units with the largest estimates first (`targetingCurve`, its area the RATE of Yadlowsky et al.),
 * and the value of a rule of whom to treat (`evaluatePolicy`). `validateEffects` runs them all.
 */

import { type Estimate, estimate, OmaiError } from '../base/index.ts'
import { bootstrapIndices, foldIn, type Key, key as makeKey } from '../random/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { covariance, mean, prepare, twoSided, variance, wls } from './_dense.ts'
import type { CausalData } from './data.ts'
import { doublyRobustScores, nuisancesFor } from './estimation.ts'
import type { NuisanceOptions } from './nuisance.ts'

/** The doubly robust scores of the units of a study. */
export interface EffectScores {
  /** The score of each unit untreated and treated `[n, 2]`. */
  readonly arms: Tensor<'float64'>
  /** Their difference, each unit's estimate of the effect `[n]`. */
  readonly effect: Tensor<'float64'>
  /** The propensity score each was weighted by `[n]`. */
  readonly propensity: Tensor<'float64'>
}

const column = (values: Float64Array): Tensor<'float64'> =>
  fromStorage(values, [values.length], 'float64') as Tensor<'float64'>

/**
 * The doubly robust (AIPW) scores of every unit of a study, with the propensity and outcome models cross-fitted: each
 * unit is scored by models fitted without it.
 *
 * @param data - Covariates, treatment and outcome.
 * @param options - The nuisance learners, `folds` (default 5; 1 fits on all units), `clip` and the key.
 * @returns The scores of both arms, the effect scores and the propensities.
 * @index function Cross-fitted doubly robust scores of a study's units.
 * @example
 * ```ts
 * import { effectScores } from 'omai-engine/causal'
 * const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i)])
 * const treatment = x.map((_, i) => i % 2)
 * const outcome = x.map((_, i) => 3 * (i % 2))
 * const s = effectScores({ x, treatment, outcome }, { folds: 2 })
 * Number(s.effect.data[0]?.toFixed(6)) // => 3
 * ```
 */
export function effectScores(
  data: CausalData,
  options: NuisanceOptions & { readonly folds?: number } = {},
): EffectScores {
  const p = prepare(data.x, data.treatment, data.outcome, 'effectScores')
  const nu = nuisancesFor(p, { ...options, folds: options.folds ?? 5 })
  const arms = doublyRobustScores(p, nu)
  const effect = Float64Array.from({ length: p.n }, (_, i) => (arms.data[2 * i + 1] ?? 0) - (arms.data[2 * i] ?? 0))
  return { arms, effect: column(effect), propensity: column(Float64Array.from(nu.e)) }
}

/** The mean of values with its standard error and interval. */
function meanEstimate(values: ArrayLike<number>, level: number): Estimate {
  const v = Float64Array.from(values)
  return estimate(mean(v), v.length > 1 ? Math.sqrt(variance(v, 1) / v.length) : Number.NaN, level)
}

/** A value per unit, checked against the number of units. */
function perUnit(values: TensorLike, n: number, who: string, what: string): Float64Array {
  const v = Float64Array.from(toFlat(asTensor(values)))
  if (v.length !== n) throw new OmaiError('shape', `${who}: ${v.length} ${what} for ${n} units`)
  if (!v.every(Number.isFinite)) throw new OmaiError('value', `${who}: a value of the ${what} is not finite`)
  return v
}

/** What a rule of which action each unit gets is worth. */
export interface PolicyEvaluation {
  /** The mean score of the rule's actions: the mean outcome had the rule been followed. */
  readonly value: Estimate
  /** The same had every unit been given one action, for each action. */
  readonly arms: readonly Estimate[]
  /** The rule less the best single action for everyone, compared unit by unit. */
  readonly gain: Estimate
  /** The share of units the rule gives each action. */
  readonly share: readonly number[]
  readonly n: number
}

/**
 * The value of a rule on held-out units from their doubly robust scores: the mean score of the action the rule gives
 * each, against giving everyone the same action. Larger scores are better outcomes.
 *
 * @param actions - The action of each unit (an index into the columns of `scores`).
 * @param scores - The score of each unit under each action `[n, actions]`.
 * @param options - The confidence `level` (default 0.95).
 * @returns The value, the constant rules' values, the gain over the best of them and the shares.
 * @throws OmaiError with code `value` for an action that is not a column, `shape` when the lengths disagree.
 * @index function Value of a treatment rule on held-out data, with standard errors.
 * @example
 * ```ts
 * import { evaluatePolicy } from 'omai-engine/causal'
 * const scores = [[1, 0], [1, 0], [0, 1], [0, 1]]
 * const rule = evaluatePolicy([0, 0, 1, 1], scores)
 * rule.value.value // => 1
 * rule.gain.value // => 0.5
 * ```
 */
export function evaluatePolicy(
  actions: TensorLike,
  scores: TensorLike,
  options: { readonly level?: number } = {},
): PolicyEvaluation {
  const s = asTensor(scores) as Tensor
  if (s.shape.length !== 2) throw new OmaiError('shape', 'evaluatePolicy: the scores are [units, actions]')
  const [n = 0, k = 0] = s.shape
  const chosen = perUnit(actions, n, 'evaluatePolicy', 'actions')
  if (!chosen.every((a) => Number.isInteger(a) && a >= 0 && a < k))
    throw new OmaiError('value', `evaluatePolicy: the actions are whole numbers below ${k}`)
  const flat = toFlat(s)
  const level = options.level ?? 0.95
  const own = Float64Array.from({ length: n }, (_, i) => flat[i * k + (chosen[i] as number)] as number)
  const columns = Array.from({ length: k }, (_, a) =>
    Float64Array.from({ length: n }, (_, i) => flat[i * k + a] as number),
  )
  const arms = columns.map((c) => meanEstimate(c, level))
  const best = arms.reduce((b, e, a) => (e.value > (arms[b] as Estimate).value ? a : b), 0)
  const gain = meanEstimate(
    own.map((v, i) => v - ((columns[best] as Float64Array)[i] as number)),
    level,
  )
  const share = Array.from({ length: k }, (_, a) => chosen.filter((c) => c === a).length / n)
  return { value: meanEstimate(own, level), arms, gain, share, n }
}

/** The best linear predictor of the effect scores from the estimates. */
export interface CalibrationTest {
  readonly intercept: Estimate
  /** 1 for estimates of the right size; 0 for estimates that say nothing about who gains more. */
  readonly slope: Estimate
  /** Two-sided p-value of slope 0: small when the estimates find a real difference between units. */
  readonly pValue: number
  /** Two-sided p-value of slope 1: small when the differences are over- or under-stated. */
  readonly calibratedPValue: number
}

/**
 * The calibration test of an effect model (Chernozhukov et al. 2018; econml's `BLPEvaluator`): least squares of the
 * held-out effect scores on an intercept and the estimated effects, with heteroskedasticity-robust (HC1) errors. A slope
 * of zero says the estimates carry no information about which units gain more.
 *
 * @param predictions - The estimated effect of each unit.
 * @param effects - Each unit's effect score (`effectScores(data).effect`).
 * @param options - The confidence `level` (default 0.95).
 * @returns The coefficients and the two p-values.
 * @throws OmaiError with code `value` when every estimate is the same.
 * @index function Test whether estimated effects predict held-out effect scores.
 * @example
 * ```ts
 * import { calibrationTest } from 'omai-engine/causal'
 * const t = calibrationTest([0, 1, 2, 3], [1.1, 2.9, 5.1, 6.9])
 * Number(t.slope.value.toFixed(3)) // => 1.96
 * ```
 */
export function calibrationTest(
  predictions: TensorLike,
  effects: TensorLike,
  options: { readonly level?: number } = {},
): CalibrationTest {
  const y = Float64Array.from(toFlat(asTensor(effects)))
  const n = y.length
  const tau = perUnit(predictions, n, 'calibrationTest', 'estimates')
  if (n < 3 || tau.every((v) => v === tau[0]))
    throw new OmaiError('value', 'calibrationTest: needs three units and estimates that differ')
  const design = Float64Array.from({ length: 2 * n }, (_, i) => (i % 2 === 0 ? 1 : (tau[(i - 1) / 2] as number)))
  const fit = wls(design, n, 2, y)
  const cov = covariance(fit, design, 'HC1')
  const level = options.level ?? 0.95
  const at = (j: number): Estimate => estimate(fit.beta[j] as number, Math.sqrt(cov[3 * j] as number), level)
  const slope = at(1)
  const se = slope.standardError ?? Number.NaN
  return {
    intercept: at(0),
    slope,
    pValue: twoSided(slope.value / se),
    calibratedPValue: twoSided((slope.value - 1) / se),
  }
}

/** Units grouped by their estimated effect. */
export interface EffectGroup {
  readonly n: number
  /** The range of the estimates in the group. */
  readonly lower: number
  readonly upper: number
  /** The mean estimate. */
  readonly predicted: number
  /** The mean effect score: what held-out data say the group's effect is. */
  readonly estimate: Estimate
}

/** The effect by group, and how close the estimates come to it. */
export interface GroupedEffects {
  /** The groups, from the smallest estimates to the largest. */
  readonly groups: readonly EffectGroup[]
  /**
   * `1 - sum_g w_g |estimate_g - predicted_g| / sum_g w_g |estimate_g - average|`, with `w_g` the share of units in the
   * group (econml's calibration R^2): 1 for groups estimated exactly, 0 or less for no better than the average effect.
   */
  readonly calibrationR2: number
}

/**
 * The group average treatment effects (GATES) of an effect model on held-out data: the units are put in equal groups by
 * their estimated effect, and each group's effect is estimated from its effect scores.
 *
 * @param predictions - The estimated effect of each unit.
 * @param effects - Each unit's effect score.
 * @param options - The number of `groups` (default 5) and the confidence `level`.
 * @returns The groups and the calibration R^2.
 * @throws OmaiError with code `value` when there are fewer units than groups.
 * @index function Held-out effect in groups ordered by the estimated effect.
 * @example
 * ```ts
 * import { groupedEffects } from 'omai-engine/causal'
 * const g = groupedEffects([0, 0, 1, 1], [0.1, -0.1, 0.8, 1.2], { groups: 2 })
 * g.groups.map((group) => group.estimate.value) // => [0, 1]
 * g.calibrationR2 // => 1
 * ```
 */
export function groupedEffects(
  predictions: TensorLike,
  effects: TensorLike,
  options: { readonly groups?: number; readonly level?: number } = {},
): GroupedEffects {
  const y = Float64Array.from(toFlat(asTensor(effects)))
  const n = y.length
  const tau = perUnit(predictions, n, 'groupedEffects', 'estimates')
  const count = options.groups ?? 5
  if (!Number.isInteger(count) || count < 1 || count > n)
    throw new OmaiError('value', `groupedEffects: ${count} groups of ${n} units`)
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (tau[a] as number) - (tau[b] as number) || a - b)
  const average = mean(y)
  let off = 0
  let spread = 0
  const groups = Array.from({ length: count }, (_, g): EffectGroup => {
    const rows = order.slice(Math.floor((n * g) / count), Math.floor((n * (g + 1)) / count))
    const predicted = rows.reduce((a, i) => a + (tau[i] as number), 0) / rows.length
    const found = meanEstimate(
      rows.map((i) => y[i] as number),
      options.level ?? 0.95,
    )
    off += (rows.length / n) * Math.abs(found.value - predicted)
    spread += (rows.length / n) * Math.abs(found.value - average)
    return {
      n: rows.length,
      lower: tau[rows[0] as number] as number,
      upper: tau[rows.at(-1) as number] as number,
      predicted,
      estimate: found,
    }
  })
  return { groups, calibrationR2: 1 - off / spread }
}

/** The gain from treating by the estimates, as more units are treated. */
export interface TargetingCurve {
  /** The share of units treated, `k / n` `[n]`. */
  readonly fraction: Tensor<'float64'>
  /** The mean effect of the top share less the average effect `[n]` (the targeting operator characteristic). */
  readonly toc: Tensor<'float64'>
  /** The area under it: the gain averaged over the shares (the rank-weighted average treatment effect). */
  readonly autoc: Estimate
  /** The area weighted by the share treated (the Qini coefficient). */
  readonly qini: Estimate
}

/** The curve and its two areas for units in the order given by the estimates, ties sharing their mean score. */
function targeting(tau: Float64Array, y: Float64Array): { toc: Float64Array; autoc: number; qini: number } {
  const n = y.length
  const order = Int32Array.from({ length: n }, (_, i) => i).sort(
    (a, b) => (tau[b] as number) - (tau[a] as number) || a - b,
  )
  const average = mean(y)
  const toc = new Float64Array(n)
  let autoc = 0
  let qini = 0
  let total = 0
  let start = 0
  while (start < n) {
    let end = start + 1
    while (end < n && tau[order[end] as number] === tau[order[start] as number]) end++
    let tied = 0
    for (let k = start; k < end; k++) tied += y[order[k] as number] as number
    tied /= end - start
    for (let k = start; k < end; k++) {
      total += tied
      const gain = total / (k + 1) - average
      toc[k] = gain
      autoc += gain / n
      qini += (gain * (k + 1)) / (n * n)
    }
    start = end
  }
  return { toc, autoc, qini }
}

/**
 * The targeting operator characteristic of an effect model on held-out data and its areas, AUTOC and Qini (Yadlowsky et
 * al. 2021; grf's `rank_average_treatment_effect`), with bootstrap standard errors. Zero areas say that treating by the
 * estimates does no better than treating at random.
 *
 * @param predictions - The estimated effect (or any priority) of each unit.
 * @param effects - Each unit's effect score.
 * @param options - Bootstrap `replicates` (default 200), the `key` and the confidence `level`.
 * @returns The curve and the two areas.
 * @index function Targeting curve, AUTOC and Qini of effect estimates on held-out data.
 * @example
 * ```ts
 * import { targetingCurve } from 'omai-engine/causal'
 * const c = targetingCurve([2, 1], [3, 1], { replicates: 10 })
 * Array.from(c.toc.data) // => [1, 0]
 * c.autoc.value // => 0.5
 * ```
 */
export function targetingCurve(
  predictions: TensorLike,
  effects: TensorLike,
  options: { readonly replicates?: number; readonly key?: Key; readonly level?: number } = {},
): TargetingCurve {
  const y = Float64Array.from(toFlat(asTensor(effects)))
  const n = y.length
  const tau = perUnit(predictions, n, 'targetingCurve', 'estimates')
  const own = targeting(tau, y)
  const key = options.key ?? makeKey(0)
  const replicates = options.replicates ?? 200
  const areas: { autoc: number; qini: number }[] = []
  for (let r = 0; r < replicates; r++) {
    const rows = toFlat(bootstrapIndices(foldIn(key, r), n))
    areas.push(
      targeting(
        Float64Array.from(rows, (i) => tau[i] as number),
        Float64Array.from(rows, (i) => y[i] as number),
      ),
    )
  }
  const level = options.level ?? 0.95
  const spread = (of: (a: { autoc: number; qini: number }) => number): number =>
    Math.sqrt(variance(Float64Array.from(areas, of), 1))
  return {
    fraction: column(Float64Array.from({ length: n }, (_, k) => (k + 1) / n)),
    toc: column(own.toc),
    autoc: estimate(
      own.autoc,
      spread((a) => a.autoc),
      level,
    ),
    qini: estimate(
      own.qini,
      spread((a) => a.qini),
      level,
    ),
  }
}

/** Every check of an effect model on held-out data. */
export interface EffectValidation {
  readonly scores: EffectScores
  /** The average effect, from the scores (the AIPW estimate). */
  readonly ate: Estimate
  readonly calibration: CalibrationTest
  readonly grouped: GroupedEffects
  readonly targeting: TargetingCurve
  /** The rule "treat whoever the model says gains". */
  readonly policy: PolicyEvaluation
}

/**
 * Check an effect model on a study it was not fitted to (econml's `DRTester`): cross-fit the nuisance models on the
 * held-out study, score every unit, and run the calibration test, the grouped effects, the targeting curve and the value
 * of treating whoever the model says gains.
 *
 * @param predictions - The model's estimated effect for each unit of the held-out study.
 * @param data - The held-out study.
 * @param options - The nuisance learners, `folds`, `groups`, bootstrap `replicates`, `level` and key.
 * @returns The checks.
 * @index function Check effect estimates on held-out data: calibration, groups, targeting, rule.
 * @example
 * ```ts
 * import { validateEffects } from 'omai-engine/causal'
 * const x = Array.from({ length: 80 }, (_, i) => [i % 8])
 * const treatment = x.map((_, i) => (Math.sin(3 * i) > 0 ? 1 : 0))
 * const outcome = x.map(([v], i) => (treatment[i] ?? 0) * ((v ?? 0) - 3.5))
 * const truth = x.map(([v]) => (v ?? 0) - 3.5)
 * const check = validateEffects(truth, { x, treatment, outcome }, { folds: 2, replicates: 20 })
 * check.calibration.pValue < 0.01 // => true
 * check.policy.share[1] // => 0.5
 * ```
 */
export function validateEffects(
  predictions: TensorLike,
  data: CausalData,
  options: NuisanceOptions & {
    readonly folds?: number
    readonly groups?: number
    readonly replicates?: number
    readonly level?: number
  } = {},
): EffectValidation {
  const scores = effectScores(data, options)
  const n = scores.effect.data.length
  const tau = perUnit(predictions, n, 'validateEffects', 'estimates')
  const level = options.level ?? 0.95
  return {
    scores,
    ate: meanEstimate(scores.effect.data, level),
    calibration: calibrationTest(tau, scores.effect, { level }),
    grouped: groupedEffects(tau, scores.effect, {
      level,
      ...(options.groups === undefined ? {} : { groups: options.groups }),
    }),
    targeting: targetingCurve(tau, scores.effect, {
      level,
      ...(options.replicates === undefined ? {} : { replicates: options.replicates }),
      ...(options.key === undefined ? {} : { key: options.key }),
    }),
    policy: evaluatePolicy(
      tau.map((v) => (v > 0 ? 1 : 0)),
      scores.arms,
      { level },
    ),
  }
}
