/**
 * One call that reads everything the importance checks say about a fitted guide from one set of draws: the Pareto k-hat and its
 * reading, the importance ESS, the importance-weighted evidence, the ELBO, the gap between them, the importance-corrected moments,
 * and a one-line verdict in plain language. `diagnoseFit` of the methods' posteriors is this function at the posterior's own
 * guide, parameters and model; `diagnosticsJson` is the record it puts on the posterior.
 */

import type { Json } from '../../../base/index.ts'
import type { Model } from '../../primitives.ts'
import { type ElboSiteTerm, type GuideDrawOptions, guideRatios } from './guide-ratios.ts'
import { boundOfRatios, type ImportanceBound } from './importance-bound.ts'
import { type PsisKhat, psisOfRatios } from './psis.ts'

/** The result of {@link diagnoseGuide}: the two records of the checks and what they say together. */
export interface GuideDiagnostics {
  /** The Pareto k-hat, the ESS and the importance-corrected moments. */
  readonly psis: PsisKhat
  /** The importance-weighted evidence, the ELBO and the gap. */
  readonly bound: ImportanceBound
  /** The largest |meanShift| of the coordinates: how far the importance correction moves a mean, in corrected standard deviations. */
  readonly maxMeanShift: number
  /** The largest and the smallest `sdRatio`: above 1 the guide is too narrow on that coordinate. */
  readonly maxSdRatio: number
  readonly minSdRatio: number
  /** What the importance correction finds off apart from the k-hat (too narrow, too wide, a mean that moves, few draws that count). */
  readonly notes: readonly string[]
  /** One line in plain language: whether the guide is a good approximation and, if not, what is off. */
  readonly verdict: string
  /** Whether the verdict is that the guide is not a reliable approximation (k-hat above 0.7, or no usable weights). */
  readonly flagged: boolean
  /** Not flagged, but the k-hat is in the `ok` band or `notes` is not empty: a fit to look at before relying on it. */
  readonly warned: boolean
  /** The ELBO of the same draws site by site: which site the bound, and so the guide, loses on. Only when asked (`bySite`). */
  readonly sites?: readonly ElboSiteTerm[]
}

/** What the importance correction says is off, apart from the k-hat: a guide too narrow or too wide, a mean that moves, few draws that count. */
function notesOf(psis: PsisKhat, maxMeanShift: number, maxSdRatio: number, minSdRatio: number): string[] {
  const notes: string[] = []
  if (maxSdRatio > 1.25)
    notes.push(`the guide is too narrow (corrected sd up to ${maxSdRatio.toFixed(2)} times the guide's)`)
  if (minSdRatio < 0.8)
    notes.push(`the guide is too wide (corrected sd down to ${minSdRatio.toFixed(2)} times the guide's)`)
  if (maxMeanShift > 0.5) notes.push(`a mean is off by ${maxMeanShift.toFixed(2)} sd`)
  if (psis.essFraction < 0.3)
    notes.push(`only ${(100 * psis.essFraction).toFixed(0)}% of the draws carry weight in the importance correction`)
  return notes
}

function verdictOf(psis: PsisKhat, bound: ImportanceBound, notes: readonly string[]): string {
  const k = Number.isFinite(psis.khat) ? psis.khat.toFixed(2) : 'infinite'
  const gap = Number.isFinite(bound.gap) ? `; the ELBO is ${bound.gap.toFixed(2)} nats below the evidence` : ''
  if (psis.level === 'bad')
    return `The guide is not a reliable approximation of the posterior (k-hat ${k}${gap}): use a richer guide or another method, and do not trust its means or intervals.`
  const tail = notes.length === 0 ? '' : `, but ${notes.join(' and ')}`
  if (psis.level === 'ok') return `The guide is a usable but imperfect approximation (k-hat ${k}${gap})${tail}.`
  if (notes.length > 0) return `The guide passes the k-hat check but is imperfect (k-hat ${k}${gap})${tail}.`
  return `The guide matches the posterior well (k-hat ${k}${gap}).`
}

/**
 * Everything the importance checks say about a fitted guide, from one set of S draws: k-hat and its level, the importance ESS,
 * the importance-weighted log evidence, the ELBO and the gap, the importance-corrected moments, and a plain-language verdict.
 * `flagged` is true when the guide is not a reliable approximation: k-hat above 0.7 (Yao et al. 2018), a point mass, or no
 * draw with a finite weight; `warned` when it is not flagged but the k-hat is between 0.5 and 0.7 or the importance correction
 * finds the guide too narrow, too wide or off in a mean, or few draws carrying the weight.
 *
 * @param guide - An automatic guide or a guide written by hand, with parameters in `options.params`.
 * @param model - The model.
 * @param options - The guide's parameters, the key and the number of draws (default 1000, at least 25); `bySite` also
 *   gives the ELBO site by site, which evaluates the site densities of every draw again.
 * @returns The records and the verdict.
 * @throws OmaiError with code `value` for fewer than 25 draws.
 * @concept variational-inference
 * @index function Importance checks of a fitted guide in one call, with a verdict.
 * @example
 * ```ts
 * import { autoNormal, diagnoseGuide, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * // A guide far too narrow for N(1, 1/2) is flagged by its k-hat.
 * const params = { m_auto_loc: 1, m_auto_scale: 0.1 }
 * const d = diagnoseGuide(autoNormal(model), model, { params, key: key(0), draws: 400 })
 * [d.psis.level, d.flagged, d.verdict.startsWith('The guide is not a reliable')] // => ['bad', true, true]
 * ```
 */
export function diagnoseGuide<D = void>(
  guide: Model<D>,
  model: Model<D>,
  options: GuideDrawOptions<D> & { readonly bySite?: boolean },
): GuideDiagnostics {
  const r = guideRatios(guide, model, options)
  const psis = psisOfRatios(r.logRatios, r.values, r.degenerate)
  const bound = boundOfRatios(r.logRatios, r.degenerate)
  const moments = psis.moments ?? []
  const maxMeanShift = moments.reduce((a, m) => Math.max(a, Math.abs(m.meanShift)), 0)
  const maxSdRatio = moments.length === 0 ? Number.NaN : moments.reduce((a, m) => Math.max(a, m.sdRatio), 0)
  const minSdRatio =
    moments.length === 0 ? Number.NaN : moments.reduce((a, m) => Math.min(a, m.sdRatio), Number.POSITIVE_INFINITY)
  const notes = notesOf(psis, maxMeanShift, maxSdRatio, minSdRatio)
  return {
    psis,
    bound,
    maxMeanShift,
    maxSdRatio,
    minSdRatio,
    notes,
    verdict: verdictOf(psis, bound, notes),
    flagged: psis.level === 'bad',
    warned: psis.level === 'ok' || (psis.level === 'good' && notes.length > 0),
    ...(r.sites === undefined ? {} : { sites: r.sites }),
  }
}

const finite = (x: number): number | null => (Number.isFinite(x) ? x : null)

/**
 * The record {@link diagnoseGuide} puts on a posterior's `diagnostics` (key `fit`): numbers as JSON (a non-finite one is
 * `null`), the level and the verdict.
 *
 * @param d - The diagnostics of a guide.
 * @returns The JSON record.
 * @concept variational-inference
 * @example
 * ```ts
 * import { boundOfRatios, diagnosticsJson, psisOfRatios } from 'omai-engine/probprog/variational'
 * import { key, normal } from 'omai-engine/random'
 * const lr = normal(key(0), [200], { scale: 0.2 }).data
 * const d = diagnosticsJson({ psis: psisOfRatios(lr, {}), bound: boundOfRatios(lr), maxMeanShift: 0, maxSdRatio: 1, minSdRatio: 1, notes: [], verdict: 'ok', flagged: false, warned: false })
 * [d['khatLevel'], d['flagged']] // => ['good', false]
 * ```
 */
export function diagnosticsJson(d: GuideDiagnostics): Record<string, Json> {
  return {
    draws: d.psis.draws,
    khat: finite(d.psis.khat),
    khatLevel: d.psis.level,
    reliable: d.psis.reliable,
    ess: finite(d.psis.ess),
    essFraction: finite(d.psis.essFraction),
    elbo: finite(d.bound.elbo.value),
    logEvidence: finite(d.bound.logEvidence.value),
    gap: finite(d.bound.gap),
    maxMeanShift: finite(d.maxMeanShift),
    maxSdRatio: finite(d.maxSdRatio),
    minSdRatio: finite(d.minSdRatio),
    flagged: d.flagged,
    warned: d.warned,
    notes: [...d.notes],
    interpretation: d.psis.interpretation,
    verdict: d.verdict,
    ...(d.sites === undefined
      ? {}
      : {
          sites: d.sites.map((s) => ({
            site: s.site,
            observed: s.observed,
            logP: finite(s.logP),
            logQ: finite(s.logQ),
            term: finite(s.term),
          })),
        }),
  }
}
