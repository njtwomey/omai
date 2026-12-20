import { generate, trainTestSplit } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { randomForestRegressor } from 'omai-engine/ensembles'
import { permutationImportance } from 'omai-engine/explain'
import { key } from 'omai-engine/random'
import { barChart } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Explaining models',
  lede: 'Which features a model uses, and why it made one prediction.',
  body: [
    '`omai-engine/explain` explains fitted models from outside or inside. Global views: permutation importance, partial dependence, ICE and ALE curves, SAGE. Local views of one prediction: SHAP in its exact, kernel, tree, linear and permutation forms, LIME, anchors, gradients and integrated gradients for differentiable models, and counterfactuals (what would have to change). Data valuation (data Shapley, KNN-Shapley) says which training rows mattered.',
    "Below, a random forest is fitted to Friedman's first function, whose target depends on the first five of ten features. Permutation importance on held-out rows measures how much the R² falls when one feature is shuffled.",
  ],
  reading: [
    'The features are counted from x0. The first five matter and the last five are near zero, as the true function says. x3, which enters with the largest slope (10 x3), matters most; x2, which enters as a parabola, and x4, with slope 5, matter least of the five.',
  ],
  api: ['explain'],
  examples: ['trees/classification'],
  next: [
    'Draw the partial dependence of x4 with `partialDependence`.',
    'Explain one prediction with `kernelShap`.',
    'Make two features correlated and compare permutation and conditional permutation importance.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(friedman1, { knobs: { n: 400, noise: 1 }, key: key(3) })
  const { train, test } = trainTestSplit(data, { testSize: 0.3, key: key(4) })
  const forest = randomForestRegressor({ nEstimators: 50 }).fit(train)
  // The fall in R² when each feature is shuffled, averaged over 5 shuffles.
  const options = { scoring: 'r2' as const, nRepeats: 5, key: key(5) }
  const importance = permutationImportance(forest, test, options)
  const names = importance.mean.map((_, j) => `x${j}`)
  return barChart(names, [...importance.mean], { mode, y: { label: 'fall in R² when shuffled' } })
}
// endregion
