import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { ripperClassifier } from 'omai-engine/rules'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { classField, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Rules',
  lede: 'Models a person can read: lists of if-then rules.',
  body: [
    'A rule says: if these conditions hold, predict this class. `omai-engine/rules` learns rule lists and rule sets: OneR, PRISM, CN2, RIPPER, decision tables, certifiably optimal rule lists (CORELS) and Bayesian rule lists. It also reads rules out of tree ensembles (inTrees) and finds the frequent itemsets and association rules of transactions (Apriori, FP-growth). Each rule model can print its rules.',
    'Below, RIPPER learns rules for the two moons. Every condition compares one feature with a threshold, so each rule covers a box.',
  ],
  reading: [
    'The predicted class is made of rectangles, one or more per rule, which follow the curved boundary in steps. A few rules are enough to get most rows right; the boxes are what the printed rules say.',
  ],
  api: ['rules'],
  examples: ['trees/classification'],
  next: [
    'Print the rules of the fitted model.',
    'Fit `oneRClassifier` and see the best single-feature rule.',
    'Compare with a decision tree of depth 3, whose leaves are boxes too.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 300, noise: 0.2 }, key: key(1) })
  const fitted = ripperClassifier().fit(data)
  const plane = planeOver(data.x)
  const predicted = fitted.predict(plane.grid)
  return classField({ plane, values: predicted, labels: data.y, mode, label: 'predicted class' })
}
// endregion
