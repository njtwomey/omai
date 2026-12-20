import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { validationCurve } from 'omai-engine/learn/model-selection'
import { key } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { mean, tensor } from 'omai-engine/tensor'
import { gridSearchCv } from 'omai-engine/tune'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Validate and tune',
  lede: 'Score a model on rows it did not see, and let a search choose its options.',
  body: [
    'A score on the training rows flatters a model. Cross-validation splits the rows into folds, fits on all but one and scores on the one left out, once per fold. `crossValidate` does this for one configuration; `validationCurve` does it for each value of one option.',
    'The searches in `omai-engine/tune` are estimators too: `gridSearchCv(estimator, grid)` tries every combination with cross-validation and refits the best on all the rows. `randomizedSearchCv` and `tune` with a sampler search larger spaces.',
    'Below, the kernel width `gamma` of a support vector classifier is varied over three orders of magnitude, with five folds at each value, and a grid search over `gamma` and `C` picks its best pair.',
  ],
  reading: [
    "The training score keeps rising with `gamma`: a narrower kernel bends the boundary round more rows. The validation score levels off and the folds spread apart. The diamond is the grid search's choice, with its mean validation accuracy.",
  ],
  api: ['learn/model-selection', 'tune', 'metrics'],
  examples: ['learn/cross-validation', 'metrics/roc'],
  next: [
    'Add `C` values to the grid and see whether the choice of `gamma` moves.',
    "Use `scoring: 'roc_auc'` in `validationCurve`.",
    'Replace the grid search with `randomizedSearchCv` over the same space.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 120, noise: 0.3 }, key: key(0) })
  const model = svc({ kernel: 'rbf', C: 1 })
  // Five-fold scores of each kernel width, on the training and the held-out rows.
  const gammas = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
  const curve = validationCurve(model, data, 'gamma', gammas, { cv: 5, scoring: 'accuracy' })
  const train = mean(tensor(curve.trainScores), 1)
  const test = mean(tensor(curve.testScores), 1)
  // Every fold's held-out score, as a point.
  const foldX = curve.testScores.flatMap((row, i) => row.map(() => gammas[i] ?? 0))
  const foldY = curve.testScores.flat()
  // A grid search over the width and the penalty.
  const grid = { gamma: [0.01, 0.1, 1, 10], C: [0.1, 1, 10] }
  const search = gridSearchCv(model, grid, { cv: 5 }).fit(data)
  const chosen = search.bestParams as { readonly gamma: number }
  const marker = { colour: 'fg', symbol: 'diamond', size: 14 } as const
  return cartesian(
    [
      lines([{ x: gammas, y: train, name: 'training' }], { mode }),
      lines([{ x: gammas, y: test, name: 'validation' }], { mode, colourOffset: 1 }),
      points([{ x: foldX, y: foldY, name: 'folds', colour: 'tab1', size: 5 }], { mode }),
      points([{ x: [chosen.gamma], y: [search.bestScore], name: 'grid search', ...marker }], { mode }),
    ],
    { mode, x: { label: 'gamma', scale: 'log', limits: [0.008, 12] }, y: { label: 'accuracy' } },
  )
}
// endregion
