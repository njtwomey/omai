// The survival losses of gradient boosting (Cox's partial likelihood and the accelerated-failure-time likelihoods), as
// loss specifications over the raw scores the stages add up to. The target is `[n, 2]`: the observed time and the event
// indicator, as the library's `survivalData` makes them.
import { OmaiError } from '../base/index.ts'
import {
  type AftError,
  aftLocationDerivatives,
  breslowBaseline,
  coxLossPlan,
  coxScoreDerivatives,
} from '../survival/index.ts'
import { asTensor, type TensorLike, toFlat } from '../tensor/index.ts'
import type { BoostingSettings, LossSpec } from './_boosting.ts'

/** The survival losses: Cox's partial likelihood, and the AFT likelihood with a normal, logistic or extreme-value error. */
export type SurvivalLoss = 'cox' | 'aft_normal' | 'aft_logistic' | 'aft_extreme'
/** The survival losses, as an option table lists them. */
export const SURVIVAL_LOSSES: readonly SurvivalLoss[] = ['cox', 'aft_normal', 'aft_logistic', 'aft_extreme']

/** Whether a loss name is one of the survival losses. */
export const isSurvivalLoss = (loss: string): loss is SurvivalLoss =>
  loss === 'cox' || loss === 'aft_normal' || loss === 'aft_logistic' || loss === 'aft_extreme'

/** The error distribution of an AFT loss. */
const errorOf = (loss: SurvivalLoss): AftError =>
  loss === 'aft_normal' ? 'normal' : loss === 'aft_logistic' ? 'logistic' : 'extreme'

/** Observed times and event indicators read from a `[n, 2]` target. */
export interface SurvivalTargets {
  readonly time: Float64Array
  readonly event: Float64Array
}

/** Read the two columns of a survival target. */
export function survivalTargets(y: TensorLike, who: string, n: number): SurvivalTargets {
  const t = asTensor(y)
  if (!(t.shape.length === 2 && t.shape[1] === 2 && t.shape[0] === n))
    throw new OmaiError(
      'shape',
      `${who}: a survival loss needs targets [n, 2] (time, event), got [${t.shape.join(', ')}]`,
    )
  const flat = toFlat(t)
  const time = Float64Array.from({ length: n }, (_, i) => flat[2 * i] ?? 0)
  const event = Float64Array.from({ length: n }, (_, i) => flat[2 * i + 1] ?? 0)
  for (let i = 0; i < n; i++)
    if (!(time[i] ?? 0) || !(event[i] === 0 || event[i] === 1))
      throw new OmaiError('value', `${who}: row ${i} needs a positive time and an event indicator of 0 or 1`)
  return { time, event }
}

const pick = (values: Float64Array, rows: readonly number[]): Float64Array =>
  Float64Array.from(rows, (r) => values[r] ?? 0)

/** The loss specification of a survival loss on given targets. */
export function survivalLossSpec(h: Pick<BoostingSettings, 'loss' | 'sigma'>, targets: SurvivalTargets): LossSpec {
  const loss = h.loss as SurvivalLoss
  const { time, event } = targets
  const n = time.length
  // The leaf value of a Newton step: the summed gradient over the summed curvature of the rows of the leaf.
  const newton = (rows: readonly number[], gradient: Float64Array, weight: Float64Array): number => {
    let g = 0
    let w = 0
    for (const r of rows) {
      g += gradient[r] ?? 0
      w += weight[r] ?? 0
    }
    return w < 1e-12 ? 0 : g / w
  }
  if (loss === 'cox') {
    const plan = coxLossPlan(time, event)
    let cache: { readonly f: Float64Array; readonly d: ReturnType<typeof coxScoreDerivatives> } | undefined
    const at = (f: Float64Array): ReturnType<typeof coxScoreDerivatives> => {
      if (cache?.f !== f) cache = { f, d: coxScoreDerivatives(f, plan) }
      return cache.d
    }
    return {
      k: 1,
      init: () => [0],
      gradient: (f) => at(f).gradient,
      hessian: (f) => at(f).weight,
      leaf: (rows, residual, f) => newton(rows, residual, at(f).weight),
      loss: (f, rows) => {
        const events = rows.reduce((a, r) => a + (event[r] ?? 0), 0)
        if (events === 0) return Number.NaN
        const sub = coxLossPlan(pick(time, rows), pick(event, rows))
        return -coxScoreDerivatives(pick(f, rows), sub).logLikelihood / events
      },
    }
  }
  const error = errorOf(loss)
  const scale = h.sigma ?? 1
  if (!(scale > 0)) throw new OmaiError('value', `gradientBoosting: sigma must be positive, got ${scale}`)
  const at = (f: Float64Array): ReturnType<typeof aftLocationDerivatives> =>
    aftLocationDerivatives(f, time, event, { error, scale })
  let cache: { readonly f: Float64Array; readonly d: ReturnType<typeof aftLocationDerivatives> } | undefined
  const cached = (f: Float64Array): ReturnType<typeof aftLocationDerivatives> => {
    if (cache?.f !== f) cache = { f, d: at(f) }
    return cache.d
  }
  return {
    k: 1,
    init: () => [time.reduce((a, t) => a + Math.log(t), 0) / n],
    gradient: (f) => cached(f).gradient,
    hessian: (f) => cached(f).weight,
    leaf: (rows, residual, f) => newton(rows, residual, cached(f).weight),
    loss: (f, rows) =>
      -aftLocationDerivatives(pick(f, rows), pick(time, rows), pick(event, rows), { error, scale }).logLikelihood /
      rows.length,
  }
}

/** What the fitted model keeps of a survival loss besides its trees: the baseline hazard (Cox) or the scale (AFT). */
export type SurvivalFit = {
  /** Breslow's baseline cumulative hazard at the final scores of the training rows (empty for an AFT loss). */
  readonly baseline: {
    readonly stratum: number
    readonly time: readonly number[]
    readonly cumulativeHazard: readonly number[]
  }
  /** The scale of the AFT error. */
  readonly sigma: number
}

/** The survival part of the parameters of a fitted model, from the training targets and the final raw scores. */
export function survivalFit(h: BoostingSettings, targets: SurvivalTargets, scores: ArrayLike<number>): SurvivalFit {
  const sigma = h.sigma ?? 1
  const empty = { stratum: 0, time: [], cumulativeHazard: [] }
  if (h.loss !== 'cox') return { sigma, baseline: empty }
  const [baseline] = breslowBaseline(Array.from(scores), targets.time, targets.event)
  return { sigma, baseline: baseline ?? empty }
}

export { errorOf as aftErrorOf }
