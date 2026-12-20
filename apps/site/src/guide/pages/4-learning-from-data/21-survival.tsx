import { generate } from 'omai-engine/data'
import { survivalData } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { kaplanMeier } from 'omai-engine/survival'
import { take, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Survival',
  lede: 'Time until an event, when some subjects leave before it happens.',
  body: [
    'In survival data each row has a time and whether the event was seen by then. A row without the event is censored: we know only that the event came later. Dropping those rows, or treating their times as event times, biases every estimate.',
    '`omai-engine/survival` handles censoring throughout: the Kaplan-Meier and Nelson-Aalen estimates, Cox proportional hazards, accelerated failure time models, competing risks, survival forests and boosting, and the scores made for censored data (the concordance index, the Brier score at a horizon).',
    'Below, survival times with a known hazard are split by the sign of the first covariate, whose coefficient raises the hazard, and each half gets a Kaplan-Meier curve.',
  ],
  reading: [
    'Each curve steps down at every observed event; censored rows leave the risk set without a step. The group with a positive first covariate has the higher hazard, so its curve falls faster.',
  ],
  api: ['survival'],
  examples: ['survival/late-entry'],
  next: [
    'Fit `coxPh` to all the covariates and compare its coefficients with the truth.',
    'Draw the Greenwood interval of each curve from `lower` and `upper`.',
    "Raise the dataset's `censoring` rate and see the curves end earlier.",
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(survivalData, { knobs: { n: 300 }, key: key(4) })
  // The targets are two columns: the time, and 1 if the event was seen.
  const time = toFlat(take(data.y, [0], 1))
  const event = toFlat(take(data.y, [1], 1))
  const first = toFlat(take(data.x, [0], 1))
  // Split the rows by the sign of the first covariate.
  const high = first.flatMap((v, i) => (v > 0 ? [i] : []))
  const low = first.flatMap((v, i) => (v > 0 ? [] : [i]))
  const curveOf = (rows: number[]) => kaplanMeier(take(time, rows), take(event, rows))
  const groups = [
    { name: 'first covariate above 0', curve: curveOf(high) },
    { name: 'first covariate at most 0', curve: curveOf(low) },
  ]
  const curves = groups.map(({ name, curve }) => ({
    x: [0, ...curve.time],
    y: [1, ...curve.survival],
    name,
    step: 'end' as const,
  }))
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'time' },
    y: { label: 'share still without the event', limits: [0, 1] },
  })
}
// endregion
