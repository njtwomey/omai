import { generate } from 'omai-engine/data'
import { biasedCredit } from 'omai-engine/datasets'
import { metricFrame } from 'omai-engine/fairness'
import { linearModel } from 'omai-engine/linear'
import { key } from 'omai-engine/random'
import { arange, round, take, toFlat } from 'omai-engine/tensor'
import { barChart } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Fairness',
  lede: 'Measuring how a model treats groups, and changing it when it treats them unequally.',
  body: [
    '`omai-engine/fairness` audits and mitigates. Group metrics (selection rate, error rates, calibration) are computed per group and compared as differences or ratios, as fairlearn does. Mitigation can act before training (reweighing, fair representations), during it (exponentiated gradient, a grid of constraints, adversarial debiasing) or after it (per-group thresholds, reject-option classification). Fair ranking, intersectional audits and counterfactual fairness are there too.',
    'Below, a credit dataset in which the minority group has a lower base rate, noisier measurements and labels that dropped some of its good outcomes. A logistic regression is fitted without the group column, and three rates are computed per group.',
  ],
  reading: [
    'The model approves the minority less often than the majority, following the lower rate of good outcomes in the recorded labels. Among applicants whose recorded outcome is good, it also approves fewer from the minority (a lower true-positive rate), because their measurements are noisier. Leaving the group column out did not make the model treat the groups alike.',
  ],
  api: ['fairness'],
  examples: ['fairness/reduction'],
  next: [
    'Use `optimiseThresholds` with demographic parity and compare the rates after.',
    "Set the dataset's `labelBias` to 0 and see which gaps remain.",
    'Compute `demographicParityDifference` and `equalizedOddsDifference`.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(biasedCredit, { knobs: { n: 1000 }, key: key(2) })
  // Fit on income, repayment and postcode; the group is the last column.
  const features = take(data.x, arange(3), 1)
  const group = toFlat(take(data.x, [3], 1))
  const fitted = linearModel({ family: 'binomial' }).fit({ x: features, y: data.y })
  // The model gives a probability; approve when it is above one half.
  const approved = round(fitted.predict(features))
  // Rates computed within each group's rows.
  const share = (values: unknown[]) => values.filter((v) => v === 1).length / values.length
  const tpr = (t: unknown[], p: unknown[]) => share(p.filter((_, i) => t[i] === 1))
  const rates = {
    'good outcome (recorded)': metricFrame(data.y, approved, group, (t) => share(t)),
    'approved by the model': metricFrame(data.y, approved, group, (_, p) => share(p)),
    'true-positive rate': metricFrame(data.y, approved, group, tpr),
  }
  const groups = Object.entries(rates).map(([name, frame]) => ({
    name,
    values: [frame.byGroup['0'] ?? 0, frame.byGroup['1'] ?? 0],
  }))
  return barChart(['majority', 'minority'], groups, { mode, y: { label: 'rate', limits: [0, 1] } })
}
// endregion
