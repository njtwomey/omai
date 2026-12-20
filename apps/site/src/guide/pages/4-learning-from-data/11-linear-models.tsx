import { bayesPredict, generate } from 'omai-engine/data'
import { glmCurve } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { key } from 'omai-engine/random'
import { linspace, reshape } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Linear models and GLMs',
  lede: 'One estimator for least squares, logistic, Poisson and gamma regression: the family and its link are options.',
  body: [
    'A generalised linear model has a linear score `b0 + b·x`, a link that maps the mean of the response to that score, and a family that says how the response varies around its mean. `linearModel` is that estimator, with `family` (Gaussian, binomial, Poisson, gamma, inverse Gaussian, Tweedie, negative binomial), `link`, an elastic-net penalty (`alpha`, `l1Ratio`) and a `solver`.',
    'The rest of `omai-engine/linear` is built round it: robust fits (`huber`, `theilSen`, `ransacRegressor`), quantile and expectile regression, Bayesian and online linear models, mixed models, regularisation paths, and the diagnostics of a fit (leverage, influence, Wald tables).',
    'Below, counts whose mean grows exponentially with x are fitted with a Gaussian family and with a Poisson family.',
  ],
  reading: [
    'The Gaussian fit is a straight line, so it is too high in the middle and too low at the right. The Poisson family uses the log link, so its mean is the exponential of a line and follows the true mean (dashed).',
  ],
  api: ['linear', 'dists'],
  examples: ['probprog/logistic', 'learn/cross-validation'],
  next: [
    "Try `family: 'negative-binomial'` on a `glmCurve` with `dispersion: 0.5`.",
    'Fit `quantileRegressor` at 0.1 and 0.9 to draw a band round the counts.',
    'Read the coefficient table in `fitted.exposition`.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // Counts with mean exp(0.2 + 0.8 x), drawn from a Poisson distribution.
  const knobs = { n: 120, family: 'poisson', intercept: 0.2, slope: 0.8 }
  const { data, truth } = generate(glmCurve, { knobs, key: key(2) })
  const grid = reshape(linspace(0, 3, 100), [100, 1])
  // The same estimator with two families.
  const gaussian = linearModel({ family: 'gaussian' }).fit(data)
  const poisson = linearModel({ family: 'poisson' }).fit(data)
  // The truth's function on the grid.
  const best = bayesPredict(truth, grid)
  const curves = [
    { x: grid, y: gaussian.predict(grid), name: 'Gaussian family' },
    { x: grid, y: poisson.predict(grid), name: 'Poisson family, log link' },
    { x: grid, y: best, name: 'true mean', dash: 'dashed' as const },
  ]
  const rows = points([{ x: data.x, y: data.y, name: 'counts', colour: 'muted', size: 5 }], { mode })
  return cartesian([rows, lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'count' } })
}
// endregion
