import { aipw, ipw, matching, regressionAdjustment } from 'omai-engine/causal'
import { generate } from 'omai-engine/data'
import { treatmentEffects } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { arange, item, mean, take, toFlat } from 'omai-engine/tensor'
import { barChart } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Causal inference',
  lede: 'What would have happened under another treatment, from data where treatment was not assigned at random.',
  body: [
    'When the units that got a treatment differ from those that did not, the difference in their outcomes mixes the effect of the treatment with the difference between the units. `omai-engine/causal` estimates effects under stated assumptions: adjustment for confounders (regression, inverse probability weighting, matching, doubly robust AIPW, double machine learning), heterogeneous effects (meta-learners, causal forests), instruments, discontinuities, difference-in-differences and synthetic control, the back-door and front-door criteria on a graph, and sensitivity analysis.',
    'Below, 500 units with five covariates; the covariates raise both the chance of treatment and the outcome. The true average effect is 1. The naive difference of means is compared with four adjusted estimates.',
  ],
  reading: [
    'The naive difference overstates the effect, because the treated units would have had higher outcomes anyway. Each adjusted estimate is close to the true 1; they differ by their sampling error and by what each assumes about the outcome and the treatment.',
  ],
  api: ['causal'],
  examples: ['causal/forest'],
  next: [
    "Raise the dataset's `confounding` and see the naive difference move further away.",
    'Fit a `causalForest` and draw the effect against x0, which drives its heterogeneity.',
    'Run `refute` on the AIPW estimate.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(treatmentEffects, { knobs: { n: 500 }, key: key(1) })
  // The covariates are the first five columns; the treatment is the last.
  const covariates = take(data.x, arange(5), 1)
  const treatment = toFlat(take(data.x, [5], 1))
  const study = { x: covariates, treatment, outcome: data.y }
  // The naive estimate: the difference of the two groups' mean outcomes.
  const treated = treatment.flatMap((t, i) => (t === 1 ? [i] : []))
  const control = treatment.flatMap((t, i) => (t === 1 ? [] : [i]))
  const naive = item(mean(take(data.y, treated))) - item(mean(take(data.y, control)))
  const estimates = {
    naive,
    regression: regressionAdjustment(study).estimate.value,
    IPW: ipw(study).estimate.value,
    matching: matching(study).estimate.value,
    AIPW: aipw(study).estimate.value,
  }
  const names = Object.keys(estimates)
  const axis = { label: 'estimated effect (truth 1)' }
  return barChart(names, Object.values(estimates), { mode, y: axis })
}
// endregion
