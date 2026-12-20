import { generate } from 'omai-engine/data'
import { lineData } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { key } from 'omai-engine/random'
import { linspace, reshape } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Fit, predict, score',
  lede: 'An estimator is a configuration; fitting it to data gives a model you can query.',
  body: [
    'Every model in the library follows one protocol. A factory such as `linearModel(options)` returns an estimator: a configuration and nothing more. `estimator.fit(data)` returns a fitted model, and the fitted model has the verbs of its kind: `predict`, `score`, and for a classifier `predictProba`.',
    'The options of an estimator are a space: `estimator.hyperSpace` lists each option with its range, its default and a line on what it does. The site builds its controls from these spaces, and the tuners search them.',
    'Below, one linear model is fitted three times to the same noisy line, with no penalty and with two ridge penalties (`alpha`). Each fit predicts on a grid of new inputs and is scored on the rows it was fitted to.',
  ],
  reading: [
    'With no penalty the line follows the data. As `alpha` grows the slope is pulled towards zero and the score falls: the penalty trades fit for smaller coefficients, which pays off only when there are many features and few rows.',
  ],
  api: ['linear', 'estimator', 'space'],
  examples: ['estimator/custom-model', 'ensembles/bart'],
  next: [
    "Set `family: 'binomial'` on a classification dataset such as `moons`: the same estimator is now logistic regression.",
    'Use `l1Ratio: 1` for a lasso penalty and fit `makeRegression` with many features: which coefficients go to zero?',
    'Print `linearModel().hyperSpace` and read the options it offers.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // Thirty noisy rows of the line y = 0.5 + 1.5 x.
  const { data } = generate(lineData, { knobs: { n: 30, noise: 0.4 }, key: key(3) })
  // New inputs to predict at: a column of 50 values.
  const grid = reshape(linspace(-1, 1, 50), [50, 1])
  // The same estimator with three penalties.
  const penalties = [0, 1, 5]
  const fits = penalties.map((alpha) => linearModel({ alpha }).fit(data))
  const curves = fits.map((fitted, i) => ({
    x: grid,
    y: fitted.predict(grid),
    name: `alpha ${penalties[i]}: R² ${fitted.score?.(data).toFixed(2)}`,
  }))
  const rows = points([{ x: data.x, y: data.y, name: 'rows', colour: 'muted', size: 6 }], { mode })
  return cartesian([rows, lines(curves, { mode })], {
    mode,
    x: { label: 'x' },
    y: { label: 'y' },
  })
}
// endregion
