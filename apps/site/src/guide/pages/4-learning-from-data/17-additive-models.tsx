import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { gam, s } from 'omai-engine/gam'
import { key } from 'omai-engine/random'
import { linspace, matmul, ones, reshape, take } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Generalised additive models',
  lede: 'A sum of smooth functions, one per feature, each of which you can draw.',
  body: [
    'A generalised additive model replaces each coefficient of a linear model by a smooth function: the response is `f1(x1) + f2(x2) + ...` through a link. `gam` fits each term as a penalised spline (`s`), with the smoothness of each chosen by REML, so a straight term stays straight and a curved one bends.',
    "Because the model is a sum, each term can be read on its own: `predictTerms` gives every term's contribution, and `termBand` its confidence band. `omai-engine/gam` also has additive networks and GAMLSS, where every parameter of the response distribution gets its own sum.",
    "Below, a GAM with one smooth term per feature is fitted to Friedman's first benchmark, whose true function is `10 sin(π x1 x2) + 20 (x3 - 0.5)² + 10 x4 + 5 x5` plus five features that do nothing.",
  ],
  reading: [
    'The fitted term of the third feature is a parabola that falls by 5 from the edge to the middle, as `20 (x3 - 0.5)²` does; the terms of the fourth and fifth are close to lines of slopes 10 and 5. Each term is shifted to average zero. The terms of the unused features (not drawn) are flat.',
  ],
  api: ['gam'],
  examples: ['gam/neural'],
  next: [
    'Draw the terms of the first two features: each is only half of an interaction. Fit `te(0, 1)` for them.',
    'Use `termBand` to draw a confidence band round each term.',
    'Fit `additiveRegressor` (a network per feature) and compare its shapes.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(friedman1, { knobs: { n: 150, noise: 1 }, key: key(3) })
  // One smooth term per feature.
  const terms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((j) => s(j, { k: 5 }))
  const fitted = gam({ terms }).fit(data)
  // Rows whose features all take the same value, from 0 to 1.
  const t = linspace(0, 1, 50)
  const grid = matmul(reshape(t, [50, 1]), ones([1, 10]))
  // Each term's contribution at those rows: one column per term.
  const effects = fitted.predictTerms(grid)
  const shown = [2, 3, 4]
  const curves = shown.map((j) => ({ x: t, y: take(effects, [j], 1), name: `term of x${j + 1}` }))
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'feature value' },
    y: { label: 'contribution to the prediction' },
  })
}
// endregion
