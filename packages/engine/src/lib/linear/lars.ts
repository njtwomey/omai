/**
 * Least angle regression (Efron, Hastie, Johnstone and Tibshirani): the whole piecewise-linear regularisation path of
 * the lasso, or of plain LARS, one knot per step. At each knot a variable joins the active set (or, in lasso mode,
 * leaves it when its coefficient would cross zero) and the coefficients move along the equiangular direction until
 * the next knot. `larsAlgorithm` is that as a traced `Algorithm` whose state carries the path so far; `larsPath` runs it
 * to the end; `lars` is the estimator on the iterative base, whose session shows the path growing knot by knot and
 * whose `fittedAt(t)` is the model at knot `t`; `lassoLarsIC` picks the knot by the AIC or BIC.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, observable, type RegressorAnswers, takeColumns, targetVector } from '../learn/index.ts'
import { ddot, dgemm, dgemv, lstsq, solve } from '../numerics/linalg/index.ts'
import { choice, dict, real } from '../space/index.ts'
import { fromStorage, ones, primalOf, type Tensor, type TensorLike, toFlat, zeros } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  valueTypes,
} from '../trace/index.ts'
import { affineChain } from './_chains.ts'
import {
  LARS_FIT,
  type LarsFitChannels,
  LINEAR_PREDICT,
  type LinearEstimator,
  type LinearPredictChannels,
} from './channels.ts'
import { centre, type Design, designOf, interceptFor } from './design.ts'
import { penaltyFactorsOf, projectOutUnpenalised } from './penalty-factor.ts'

/** What a step of the path did to the active set. */
export type LarsEvent = { readonly kind: 'enter' | 'leave'; readonly feature: number }

/** The state of the LARS algorithm: where the path is, and the path so far. */
export type LarsState = {
  /** The coefficients at the current knot. */
  readonly coef: number[]
  /** The residual `y - X coef` (centred, weighted). */
  readonly residual: number[]
  /** The active variables, in the order they entered. */
  readonly active: number[]
  /** The sign each active variable's correlation had when it entered. */
  readonly signs: number[]
  /** Variables left out for being collinear with the active set. */
  readonly ignored: number[]
  /** Whether the last step ended with a variable leaving (so the next step adds none). */
  readonly justLeft: boolean
  /** The penalty at every knot so far, the first being the penalty above which all coefficients are zero. */
  readonly alphas: number[]
  /** The coefficients at every knot so far. */
  readonly coefs: number[][]
  /** The event that produced each knot after the first. */
  readonly events: LarsEvent[]
  /** The events of the last step (a variable entering, and one leaving). */
  readonly lastEvents: LarsEvent[]
  /** Whether the path has reached its end. */
  readonly finished: boolean
}

/** Options of {@link larsAlgorithm}. */
export interface LarsOptions {
  /** `lar` (the plain path) or `lasso` (variables leave when they cross zero: the lasso path). */
  readonly method?: 'lar' | 'lasso'
  /** Stop once the penalty falls to this (the path is then interpolated to it by {@link coefficientsAt}). */
  readonly alphaMin?: number
  /** Stop once this many variables are active. */
  readonly maxFeatures?: number
  /** Whether to fit an intercept (by centring). */
  readonly fitIntercept?: boolean
  /**
   * Keep the coefficients non-negative (scikit-learn's `positive`; `lasso` only): only a variable with a positive
   * correlation enters, and the path is that of the non-negative lasso.
   */
  readonly positive?: boolean
  /**
   * A non-negative weight per coefficient on the L1 penalty (glmnet's `penalty.factor`), used by {@link larsPath}: the
   * path of `sum_j f_j |b_j|`, found by running LARS on the columns divided by their factors. 0 leaves a coefficient
   * unpenalised (it is in the model from the first knot), `Infinity` leaves the feature out.
   */
  readonly penaltyFactor?: readonly number[]
}

/** A LARS path: the knots, and the order in which variables entered. */
export type LarsPath = {
  /** The penalty at each knot, decreasing (scikit-learn's `alphas_`: the largest correlation over the sample count). */
  readonly alphas: number[]
  /** The coefficients at each knot `[knots][d]`. */
  readonly coefs: number[][]
  /** The variables in the order they first entered. */
  readonly order: number[]
  /** What happened at each knot after the first. */
  readonly events: LarsEvent[]
}

const EPS = Number.EPSILON
const TINY = 1e-30
/** How close to the largest correlation counts as tied, relative to it, for a step that follows a variable leaving. */
const TIE = 1e-10

/** One record of the `event` channel. */
export type ActiveSetChange = { readonly kind: string; readonly feature: number }

/** What {@link larsAlgorithm} writes. */
export interface LarsChannels {
  readonly alpha: RealSteps
  readonly active: CountSteps
  readonly coefficients: TensorSteps<'float64'>
  readonly event: Stepped<readonly ActiveSetChange[]>
}

/**
 * The channels of {@link larsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { larsChannels } from 'omai-engine/linear'
 * Object.keys(larsChannels) // => ['alpha', 'active', 'coefficients', 'event']
 * ```
 */
export const larsChannels: ChannelTable<LarsChannels> = {
  alpha: stepChannels.real('the penalty at the knot (largest absolute correlation over the sample count)', 'lower'),
  active: stepChannels.integer('variables in the active set'),
  coefficients: stepChannels.float64('the coefficients at the knot', 'coefficients'),
  event: stepChannel(
    'a variable entering or leaving the active set',
    valueTypes.record({ kind: valueTypes.text(), feature: valueTypes.integer() }),
  ),
}

/**
 * The LARS path as a traced algorithm, one knot per step. It logs the metrics `alpha` (the penalty at the knot),
 * `active` (variables in the active set) and `correlation` (the largest absolute correlation with the residual), the
 * tensor `coefficients` (`[d]`, the model at the knot) and the message `event` (a variable entering or leaving).
 *
 * @param design - Features, targets and weights (weights scale rows by their square roots).
 * @param options - The method, a penalty or size to stop at, the intercept and non-negativity.
 * @returns The algorithm.
 * @throws OmaiError `value` when `positive` is asked of the `lar` method.
 * @reference B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, Least angle regression, Annals of Statistics 32
 * (2004).
 * @example
 * ```ts
 * import { designOf, larsAlgorithm } from 'omai-engine/linear'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const design = designOf({ x: [[1, 0], [0, 1], [1, 1], [2, 1]], y: [1, 2, 3, 4] }, 'demo')
 * const end = runAlgorithm(larsAlgorithm(design, { method: 'lasso' }), { maxSteps: 20 }).state
 * end.events.map((e) => e.feature) // => [0, 1]
 * ```
 */
export function larsAlgorithm(design: Design, options: LarsOptions = {}): Algorithm<LarsState, keyof LarsChannels> {
  const method = options.method ?? 'lasso'
  const fitIntercept = options.fitIntercept ?? true
  const positive = options.positive ?? false
  if (positive && method !== 'lasso') throw new OmaiError('value', 'larsAlgorithm: positive needs method lasso')
  const alphaMin = options.alphaMin ?? 0
  const { n, d } = design.x
  const c0 = centre(design, fitIntercept)
  const x = c0.x
  const y = c0.y
  const scale = design.w.reduce((a, b) => a + b, 0)
  const maxFeatures = Math.min(options.maxFeatures ?? d, d)
  const gram = dgemm(x, x, d, n, d, { transposeA: true })
  const correlationsOf = (r: ArrayLike<number>): Float64Array => dgemv(x, n, d, r, true)
  // The size of a correlation: its absolute value, or (non-negative coefficients) only its positive side counts.
  const sized = (v: number): number => (positive ? v : Math.abs(v))
  const largest = (c: ArrayLike<number>): number => {
    let m = positive ? Number.NEGATIVE_INFINITY : 0
    for (let j = 0; j < d; j++) m = Math.max(m, sized(c[j] ?? 0))
    return m
  }
  const zeroCoef = new Array<number>(d).fill(0)
  return {
    name: `lars-${method}`,
    config: { method, alphaMin, maxFeatures, fitIntercept, positive },
    schema: channels({
      metrics: {
        alpha: {
          description: larsChannels.alpha.description,
          direction: 'lower',
        },
        active: { description: larsChannels.active.description },
      },
      tensors: { coefficients: { role: 'param', description: larsChannels.coefficients.description, shape: [d] } },
      messages: {
        event: {
          description: larsChannels.event.description,
          payload: { kind: 'enter or leave', feature: 'the variable' },
        },
      },
    }),
    init: () => {
      const residual = Array.from(y)
      const alpha = largest(correlationsOf(residual)) / scale
      return {
        coef: zeroCoef,
        residual,
        active: [],
        signs: [],
        ignored: [],
        justLeft: false,
        alphas: [alpha],
        coefs: [zeroCoef],
        events: [],
        lastEvents: [],
        finished: alpha <= Math.max(alphaMin, EPS) || d === 0 || maxFeatures === 0,
      }
    },
    step: (s) => {
      const c = correlationsOf(s.residual)
      let active = s.active
      let signs = s.signs
      let ignored = s.ignored
      const events: LarsEvent[] = []
      if (!s.justLeft) {
        // Bring in the inactive variable most correlated with the residual that is not collinear with the active set.
        for (;;) {
          let best = -1
          for (let j = 0; j < d; j++) {
            if (active.includes(j) || ignored.includes(j)) continue
            if (best < 0 || sized(c[j] ?? 0) > sized(c[best] ?? 0)) best = j
          }
          if (best < 0 || (positive && (c[best] ?? 0) <= 0)) return { ...s, ignored, finished: true }
          if (independent(gram, d, active, best)) {
            active = [...active, best]
            signs = [...signs, (c[best] ?? 0) >= 0 ? 1 : -1]
            events.push({ kind: 'enter', feature: best })
            break
          }
          ignored = [...ignored, best]
        }
      }
      // The equiangular direction: w = A (G_A^-1 s) with A = (s' G_A^-1 s)^-1/2, u = X_A w, and a = X'u.
      const m = active.length
      const sub = new Float64Array(m * m)
      for (let p = 0; p < m; p++)
        for (let q = 0; q < m; q++) sub[p * m + q] = gram[(active[p] ?? 0) * d + (active[q] ?? 0)] ?? 0
      const sA = Float64Array.from(signs)
      const z = toFlat(primalOf(solve(fromStorage(sub, [m, m], 'float64'), fromStorage(sA, [m], 'float64'))))
      const aa = 1 / Math.sqrt(ddot(sA, z))
      const w = Float64Array.from(z, (v) => v * aa)
      const u = new Float64Array(n)
      for (let p = 0; p < m; p++) {
        const j = active[p] ?? 0
        for (let i = 0; i < n; i++) u[i] = (u[i] ?? 0) + (x[i * d + j] ?? 0) * (w[p] ?? 0)
      }
      const cors = correlationsOf(u)
      const top = active.reduce((mx, j) => Math.max(mx, sized(c[j] ?? 0)), 0)
      // How far along the direction before an inactive variable ties with the active ones, or the least squares point.
      let gamma = top / aa
      // Right after a variable left, it and any copy of it are tied with the active ones at the knot itself and fall
      // behind from there: that tie is not a point to stop at (letting it straight back in would move its coefficient
      // against its sign).
      const atKnot = s.justLeft ? TIE * top : -1
      for (let j = 0; j < d; j++) {
        if (active.includes(j) || ignored.includes(j)) continue
        let candidate = gamma
        // A variable ties from above (its correlation reaching the active ones') or, unless non-negative, from below.
        const ties = [[top - (c[j] ?? 0), aa - (cors[j] ?? 0)]] as [number, number][]
        if (!positive) ties.push([top + (c[j] ?? 0), aa + (cors[j] ?? 0)])
        for (const [num, den] of ties) {
          const g = num / den
          if (num > atKnot && g > TINY && g < candidate) candidate = g
        }
        if (candidate >= gamma) continue
        // A variable collinear with the active set stays tied to it all along the path: the "tie" it makes is
        // rounding, and stopping there would let the next variable in off the equiangular line.
        if (!independent(gram, d, active, j)) {
          ignored = [...ignored, j]
          continue
        }
        gamma = candidate
      }
      // Lasso: a coefficient reaching zero first leaves the active set.
      let leaving = -1
      if (method === 'lasso') {
        let crossing = Number.POSITIVE_INFINITY
        active.forEach((j, p) => {
          const g = -(s.coef[j] ?? 0) / ((w[p] ?? 0) + TINY)
          if (g > TINY && g < crossing && g < gamma) {
            crossing = g
            leaving = j
          }
        })
        if (leaving >= 0) gamma = crossing
      }
      const coef = s.coef.slice()
      active.forEach((j, p) => {
        coef[j] = (coef[j] ?? 0) + gamma * (w[p] ?? 0)
      })
      const residual = s.residual.map((r, i) => r - gamma * (u[i] ?? 0))
      if (leaving >= 0) {
        const at = active.indexOf(leaving)
        coef[leaving] = 0
        active = active.filter((_, i) => i !== at)
        signs = signs.filter((_, i) => i !== at)
        // The active set has changed, so what was collinear with it may not be any more.
        ignored = []
        events.push({ kind: 'leave', feature: leaving })
      }
      const alpha = largest(correlationsOf(residual)) / scale
      return {
        coef,
        residual,
        active,
        signs,
        ignored,
        justLeft: leaving >= 0,
        alphas: [...s.alphas, alpha],
        coefs: [...s.coefs, coef],
        events: [...s.events, ...events],
        lastEvents: events,
        finished: alpha <= Math.max(alphaMin, EPS) || active.length >= maxFeatures,
      }
    },
    done: (s) => (s.finished ? 'converged' : undefined),
    reason: (_s, _t, status) => (status === 'converged' ? 'the path is complete' : undefined),
    observe: (s): ObservationOf<LarsChannels> => ({
      metrics: { alpha: s.alphas[s.alphas.length - 1] ?? 0, active: s.active.length },
      tensors: { coefficients: { role: 'param', value: s.coef, shape: [d] } },
      messages: s.lastEvents.map((e) => ({ kind: 'event', payload: { kind: e.kind, feature: e.feature } })),
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as LarsState,
  }
}

/** Whether variable `j` is linearly independent of the active ones, by the size of its residual after projecting on them. */
function independent(gram: Float64Array, d: number, active: readonly number[], j: number): boolean {
  const m = active.length
  const self = gram[j * d + j] ?? 0
  if (self <= 0) return false
  if (m === 0) return true
  const sub = new Float64Array(m * m)
  for (let p = 0; p < m; p++)
    for (let q = 0; q < m; q++) sub[p * m + q] = gram[(active[p] ?? 0) * d + (active[q] ?? 0)] ?? 0
  const b = Float64Array.from(active, (i) => gram[i * d + j] ?? 0)
  let projected: Float64Array
  try {
    projected = Float64Array.from(
      toFlat(primalOf(solve(fromStorage(sub, [m, m], 'float64'), fromStorage(b, [m], 'float64')))),
    )
  } catch {
    return false
  }
  return self - ddot(b, projected) > Math.sqrt(EPS) * self
}

/**
 * The coefficients at a penalty, by linear interpolation between the knots of a path (the lasso path is piecewise
 * linear in the penalty; for the plain LARS path this is the scikit-learn convention too).
 *
 * @param path - The path.
 * @param alpha - The penalty (at or above the first knot gives zeros; below the last the last knot).
 * @returns The coefficients.
 * @example
 * ```ts
 * import { coefficientsAt } from 'omai-engine/linear'
 * const path = { alphas: [2, 1, 0], coefs: [[0, 0], [1, 0], [2, 1]], order: [0, 1], events: [] }
 * coefficientsAt(path, 1.5) // => [0.5, 0]
 * coefficientsAt(path, 0.5) // => [1.5, 0.5]
 * ```
 */
export function coefficientsAt(path: LarsPath, alpha: number): number[] {
  const { alphas, coefs } = path
  if (alphas.length === 0) return []
  if (alpha >= (alphas[0] ?? 0)) return [...(coefs[0] ?? [])]
  for (let k = 1; k < alphas.length; k++) {
    const hi = alphas[k - 1] ?? 0
    const lo = alphas[k] ?? 0
    if (alpha >= lo) {
      const t = hi === lo ? 1 : (hi - alpha) / (hi - lo)
      return (coefs[k] ?? []).map((v, j) => (coefs[k - 1]?.[j] ?? 0) + t * (v - (coefs[k - 1]?.[j] ?? 0)))
    }
  }
  return [...(coefs[coefs.length - 1] ?? [])]
}

/** A path of {@link larsPath}: the knots, with the intercept at each and the features' entry order. */
export interface LarsPathResult extends LarsPath {
  /** The intercept at each knot (zero without one). */
  readonly intercepts: number[]
}

/**
 * The LARS path of a dataset, run to its end (scikit-learn's `lars_path` on centred data, the penalties its `alphas`).
 *
 * @param data - Features, targets and weights.
 * @param options - The method, where to stop, the intercept and non-negativity.
 * @returns The knots, the intercepts and the entry order.
 * @throws OmaiError `value` when `positive` is asked of the `lar` method.
 * @example
 * ```ts
 * import { larsPath } from 'omai-engine/linear'
 * const p = larsPath({ x: [[1, 0], [0, 1], [1, 1], [2, 1]], y: [1, 2, 3, 4] }, { method: 'lar' })
 * p.order // => [0, 1]
 * p.alphas.length // => 3
 * ```
 */
export function larsPath(data: LearnData, options: LarsOptions & TraceTarget = {}): LarsPathResult {
  const design = designOf(data, 'larsPath')
  if (options.penaltyFactor !== undefined) return weightedLarsPath(design, options)
  const { tracer: _tracer, policy: _policy, parent: _parent, ...lars } = options
  const end = runAlgorithm(larsAlgorithm(design, lars), {
    ...options,
    maxSteps: 8 * Math.max(1, design.x.d) + 8,
  }).state
  return pathOf(end, design, options.fitIntercept ?? true)
}

/** The LARS path with per-coefficient penalty factors, by projecting out the unpenalised and rescaling the rest. */
function weightedLarsPath(design: Design, options: LarsOptions & TraceTarget): LarsPathResult {
  const fitIntercept = options.fitIntercept ?? true
  const { n, d } = design.x
  const factors = penaltyFactorsOf(options.penaltyFactor, d, 'larsPath', true) ?? Float64Array.from(toFlat(ones([d])))
  // Features with an infinite factor are out of the model; the others are indexed into the original columns.
  const kept = Array.from(factors.keys()).filter((j) => Number.isFinite(factors[j]))
  const sub: Design = { ...design, x: takeColumns(design.x, kept) }
  const reduction = projectOutUnpenalised(
    sub,
    Float64Array.from(kept, (j) => factors[j] ?? 1),
    fitIntercept,
  )
  const k = reduction.penalised.length
  const scaled: Design = {
    ...reduction.design,
    x: {
      n,
      d: k,
      data: Float64Array.from(reduction.design.x.data, (v, i) => v / (reduction.factor[i % Math.max(k, 1)] ?? 1)),
    },
  }
  const { penaltyFactor: _ignored, tracer: _tracer, policy: _policy, parent: _parent, ...rest } = options
  const end = runAlgorithm(larsAlgorithm(scaled, { ...rest, fitIntercept: false }), {
    ...options,
    maxSteps: 8 * Math.max(1, k) + 8,
  }).state
  const toFull = (coefScaled: readonly number[]): { readonly coef: number[]; readonly intercept: number } => {
    const back = reduction.recover(coefScaled.map((v, i) => v / (reduction.factor[i] ?? 1)))
    const coef = Array.from(toFlat(zeros([d])))
    kept.forEach((j, i) => {
      coef[j] = back.coef[i] ?? 0
    })
    return { coef, intercept: back.intercept }
  }
  const original = (feature: number): number => kept[reduction.penalised[feature] ?? 0] ?? 0
  const knots = end.coefs.map(toFull)
  const events = end.events.map((e) => ({ ...e, feature: original(e.feature) }))
  const order: number[] = []
  for (const e of events) if (e.kind === 'enter' && !order.includes(e.feature)) order.push(e.feature)
  return {
    alphas: end.alphas,
    coefs: knots.map((c) => c.coef),
    order,
    events,
    intercepts: knots.map((c) => c.intercept),
  }
}

function pathOf(s: LarsState, design: Design, fitIntercept: boolean): LarsPathResult {
  const c = centre(design, fitIntercept)
  const order: number[] = []
  for (const e of s.events) if (e.kind === 'enter' && !order.includes(e.feature)) order.push(e.feature)
  return {
    alphas: s.alphas,
    coefs: s.coefs,
    order,
    events: s.events,
    intercepts: s.coefs.map((coef) => (fitIntercept ? interceptFor(c, coef) : 0)),
  }
}

/** The hyperparameters of {@link lars}. */
export interface LarsHyper {
  readonly method: 'lar' | 'lasso'
  /** The penalty to stop at: the model is the path interpolated to it (0 runs to the end of the path). */
  readonly alpha: number
  /** Stop when this many variables are active. */
  readonly nNonzeroCoefs?: number
  readonly fitIntercept: boolean
  /** Non-negative coefficients (`lasso` only). */
  readonly positive: boolean
}

/** The fitted parameters of {@link lars}: the model at the stopping point, and the path. */
export type LarsParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The penalty of the model (the stopping penalty, or where the path ended). */
  readonly alpha: number
  readonly path: LarsPath
  /** The (weighted) feature means and target mean the intercept is formed from. */
  readonly xMean: number[]
  readonly yMean: number
}

/** What a fitted LARS model offers. */
export interface LarsVerbs {
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly featureImportances: number[]
  /** The coefficients and intercept at another penalty on the path. */
  readonly modelAt: (alpha: number) => { readonly coef: number[]; readonly intercept: number }
  readonly score: (data: LearnData) => number
}

/** The verbs of a fitted LARS model (shared by {@link lars} and {@link lassoLarsIC}). */
function larsVerbs(
  p: LarsParams,
  h: Pick<LarsHyper, 'fitIntercept'>,
  chain: (x: TensorLike) => { readonly answers: { readonly predicted: () => Tensor } },
): LarsVerbs {
  const centreOf = (a: number): { readonly coef: number[]; readonly intercept: number } => {
    const coef = coefficientsAt(p.path, a)
    return { coef, intercept: h.fitIntercept ? p.yMean - ddot(p.xMean, coef) : 0 }
  }
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    nFeaturesIn: p.coef.length,
    predict,
    featureImportances: p.coef.map(Math.abs),
    modelAt: centreOf,
    score: (data) => {
      const pred = toFlat(predict(data.x))
      const truth = targetVector(data.y ?? [], 'lars', pred.length)
      const mean = truth.reduce((a, b) => a + b, 0) / truth.length
      let res = 0
      let tot = 0
      for (let i = 0; i < pred.length; i++) {
        res += ((truth[i] ?? 0) - (pred[i] ?? 0)) ** 2
        tot += ((truth[i] ?? 0) - mean) ** 2
      }
      return tot === 0 ? (res === 0 ? 1 : 0) : 1 - res / tot
    },
  }
}

const LARS_DEFAULTS: LarsHyper = { method: 'lasso', alpha: 0, fitIntercept: true, positive: false }

/**
 * Least angle regression and the lasso by LARS (`sklearn.linear_model.Lars` and `LassoLars`): the model is the point of
 * the path at penalty `alpha` (or where `nNonzeroCoefs` variables are active, or the end of the path), and the whole
 * path is part of the fit (`params.path`). A session adds one knot per step, so `fittedAt(t)` is the model at knot `t`,
 * with `solver/alpha`, `solver/active` and `solver/coefficients` logged.
 *
 * @param hyper - `method` (`lasso` or `lar`), `alpha`, `nNonzeroCoefs`, `fitIntercept`, `positive` (non-negative
 * coefficients, `lasso` only).
 * @returns The estimator.
 * @index estimator Least angle regression: the lasso path one knot per step.
 * @example
 * ```ts
 * import { lars } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * const f = lars({ method: 'lar', nNonzeroCoefs: 1 }).fit({ x: [[1, 0.1], [2, -0.1], [3, 0.2], [4, 0]], y: [1, 2, 3, 4.1] })
 * f.params.path.order[0] // => 0
 * toFlat(f.predict([[5, 0]]))[0] > 4 // => true
 * ```
 */
export function lars(
  hyper: Partial<LarsHyper> = {},
): LinearEstimator<LarsHyper, LarsState, LarsParams, LarsVerbs, LarsFitChannels> {
  return observable<
    LarsHyper,
    LarsState,
    LarsParams,
    LarsVerbs,
    never,
    RegressorAnswers,
    LarsFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'lars',
      kind: 'regressor',
      defaults: LARS_DEFAULTS,
      hyperSpace: (h) =>
        dict({
          alpha: real(0, Math.max(10, h.alpha), { default: h.alpha }),
        }),
      algorithm: (data, h) =>
        larsAlgorithm(designOf(data, 'lars'), {
          method: h.method,
          alphaMin: h.alpha,
          fitIntercept: h.fitIntercept,
          positive: h.positive,
          ...(h.nNonzeroCoefs === undefined ? {} : { maxFeatures: h.nNonzeroCoefs }),
        }),
      maxSteps: (_h, data) => 8 * Math.max(1, designOf(data, 'lars').x.d) + 8,
      params: (s, data, h) => {
        const design = designOf(data, 'lars')
        const path = pathOf(s, design, h.fitIntercept)
        const last = path.alphas[path.alphas.length - 1] ?? 0
        const alpha = h.alpha > 0 && last < h.alpha ? h.alpha : last
        const coef = alpha === last ? (path.coefs[path.coefs.length - 1] ?? []) : coefficientsAt(path, alpha)
        const c = centre(design, h.fitIntercept)
        return {
          coef: [...coef],
          intercept: h.fitIntercept ? interceptFor(c, coef) : 0,
          alpha,
          path: { alphas: path.alphas, coefs: path.coefs, order: path.order, events: path.events },
          xMean: Array.from(c.xMean),
          yMean: c.yMean,
        }
      },
      channels: { fit: LARS_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'lars'),
      verbs: (p, h, chain) => larsVerbs(p, h, chain),
    },
    { ...LARS_DEFAULTS, ...hyper },
  )
}

/** Hyperparameters of {@link lassoLarsIC}. */
export interface LassoLarsIcHyper {
  /** `aic` (default) or `bic`. */
  readonly criterion: 'aic' | 'bic'
  readonly fitIntercept: boolean
  /** The noise variance of the criterion; by default estimated from the ordinary least squares fit (which needs more rows than features). */
  readonly noiseVariance?: number
}

/** The fitted parameters of {@link lassoLarsIC}: the model at the best knot, the path and the criterion at every knot. */
export type LassoLarsIcParams = LarsParams & {
  /** The criterion at every knot of the path (scikit-learn's `criterion_`). */
  readonly criterion: number[]
  /** The non-zero coefficients at every knot. */
  readonly degreesOfFreedom: number[]
  /** The noise variance used (scikit-learn's `noise_variance_`). */
  readonly noiseVariance: number
  /** The index of the knot with the lowest criterion. */
  readonly bestKnot: number
}

/**
 * The lasso with its penalty chosen by an information criterion (`sklearn.linear_model.LassoLarsIC`): the whole lasso
 * path by LARS, the criterion `n log(2 pi sigma^2) + RSS / sigma^2 + c df` at every knot (`c` is 2 for the AIC and
 * `log n` for the BIC, `df` the number of non-zero coefficients, `sigma^2` the noise variance, by default the residual
 * variance of the ordinary least squares fit), and the knot where it is lowest. The path and the criterion are in
 * `params`; a session adds one knot per step and `fittedAt(t)` is the best knot among the first `t`.
 *
 * @param hyper - `criterion`, `fitIntercept` and an optional `noiseVariance`.
 * @returns The estimator.
 * @throws OmaiError with code `value` when the noise variance is to be estimated and there are not more rows than features.
 * @index estimator The lasso with its penalty chosen by AIC or BIC along the LARS path.
 * @example
 * ```ts
 * import { lassoLarsIC } from 'omai-engine/linear'
 * const x = Array.from({ length: 40 }, (_, i) => [Math.sin(i), Math.cos(2 * i), Math.sin(3 * i + 1), (i % 7) - 3])
 * const y = x.map((r, i) => 3 * r[0] - 2 * r[3] + 0.05 * Math.sin(11 * i))
 * const f = lassoLarsIC({ criterion: 'bic' }).fit({ x, y })
 * f.params.coef.map((c) => c !== 0) // => [true, false, false, true]
 * ```
 */
export function lassoLarsIC(
  hyper: Partial<LassoLarsIcHyper> = {},
): LinearEstimator<LassoLarsIcHyper, LarsState, LassoLarsIcParams, LarsVerbs, LarsFitChannels> {
  const defaults: LassoLarsIcHyper = { criterion: 'aic', fitIntercept: true }
  return observable<
    LassoLarsIcHyper,
    LarsState,
    LassoLarsIcParams,
    LarsVerbs,
    never,
    RegressorAnswers,
    LarsFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'lasso-lars-ic',
      kind: 'regressor',
      defaults,
      hyperSpace: (h) => dict({ criterion: choice(['aic', 'bic'] as const, { default: h.criterion }) }),
      algorithm: (data, h) =>
        larsAlgorithm(designOf(data, 'lassoLarsIC'), { method: 'lasso', alphaMin: 0, fitIntercept: h.fitIntercept }),
      maxSteps: (_h, data) => 8 * Math.max(1, designOf(data, 'lassoLarsIC').x.d) + 8,
      params: (s, data, h) => {
        const design = designOf(data, 'lassoLarsIC')
        const { n, d } = design.x
        const path = pathOf(s, design, h.fitIntercept)
        const c = centre(design, h.fitIntercept)
        let noiseVariance = h.noiseVariance
        if (noiseVariance === undefined) {
          if (n <= d + (h.fitIntercept ? 1 : 0))
            throw new OmaiError(
              'value',
              'lassoLarsIC: the noise variance cannot be estimated with no more rows than features; pass noiseVariance',
            )
          const ols = toFlat(lstsq(fromStorage(c.x, [n, d], 'float64'), fromStorage(c.y, [n], 'float64')))
          const fit = dgemv(c.x, n, d, ols)
          let rss = 0
          for (let i = 0; i < n; i++) rss += ((c.y[i] ?? 0) - (fit[i] ?? 0)) ** 2
          noiseVariance = rss / (n - d - (h.fitIntercept ? 1 : 0))
        }
        const factor = h.criterion === 'aic' ? 2 : Math.log(n)
        const degreesOfFreedom = path.coefs.map((coef) => coef.filter((v) => Math.abs(v) > Number.EPSILON).length)
        const criterion = path.coefs.map((coef, k) => {
          const fit = dgemv(c.x, n, d, coef)
          let rss = 0
          for (let i = 0; i < n; i++) rss += ((c.y[i] ?? 0) - (fit[i] ?? 0)) ** 2
          return n * Math.log(2 * Math.PI * noiseVariance) + rss / noiseVariance + factor * (degreesOfFreedom[k] ?? 0)
        })
        let bestKnot = 0
        for (const [k, v] of criterion.entries())
          if (v < (criterion[bestKnot] ?? Number.POSITIVE_INFINITY)) bestKnot = k
        const coef = [...(path.coefs[bestKnot] ?? [])]
        return {
          coef,
          intercept: path.intercepts[bestKnot] ?? 0,
          alpha: path.alphas[bestKnot] ?? 0,
          path: { alphas: path.alphas, coefs: path.coefs, order: path.order, events: path.events },
          xMean: Array.from(c.xMean),
          yMean: c.yMean,
          criterion,
          degreesOfFreedom,
          noiseVariance,
          bestKnot,
        }
      },
      channels: { fit: LARS_FIT, predict: LINEAR_PREDICT },
      chain: (p) => affineChain(p.coef, p.intercept, 'lars'),
      verbs: (p, h, chain) => larsVerbs(p, h, chain),
    },
    { ...defaults, ...hyper },
  )
}
