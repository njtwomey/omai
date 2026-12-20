import { bayesPredict, generate } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { gpRegression } from 'omai-engine/gp'
import { constantKernel, productKernel, rbfKernel } from 'omai-engine/kernels'
import { key } from 'omai-engine/random'
import { add, linspace, mul, reshape, sub } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Gaussian processes',
  lede: 'A prior over functions, updated by the rows: a mean and an honest spread, widest where there is no data.',
  body: [
    'A Gaussian process says that the values of a function at any set of inputs are jointly Gaussian, with a covariance given by a kernel. After seeing the rows, the values at new inputs are still Gaussian; their mean is the prediction and their spread the uncertainty.',
    "`gpRegression` fits the kernel's hyperparameters (length scale, signal and noise) by maximising the marginal likelihood, one L-BFGS step per session step. `predictWithStd` gives the mean and the standard deviation; `sample` draws whole functions. `omai-engine/gp` also has classification, sparse and variational GPs.",
    'Below, a GP with a scaled RBF kernel is fitted to fifteen noisy rows of a sine.',
  ],
  reading: [
    'The band is two standard deviations each side of the mean. It is narrow near the rows and widens between them and past the ends, where the data say less; the true function (dashed) stays inside it.',
  ],
  api: ['gp', 'kernels'],
  examples: ['gp/regression'],
  next: [
    'Draw five functions from the posterior with `fitted.sample(grid, 5, key)`.',
    'Switch on `gp/logMarginalLikelihood` and watch the fit climb.',
    'Use a periodic kernel from `omai-engine/kernels` and see the band in the gap close.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data, truth } = generate(sineCurve, { knobs: { n: 15, noise: 0.1 }, key: key(9) })
  // A scaled RBF kernel; its scale and length are fitted, the noise variance is given.
  const kernel = productKernel(constantKernel({ value: 1 }), rbfKernel({ lengthScale: 0.3 }))
  const fitted = gpRegression({ kernel, alpha: 0.01 }).fit(data)
  // The posterior mean and standard deviation on a grid.
  const grid = reshape(linspace(-0.1, 1.1, 200), [200, 1])
  const { mean, std } = fitted.predictWithStd(grid)
  const spread = mul(std, 2)
  const area = { x: grid, lower: sub(mean, spread), upper: add(mean, spread), name: 'mean ± 2 sd' }
  // The truth's function on the grid.
  const best = bayesPredict(truth, grid)
  const curves = [
    { x: grid, y: mean, name: 'posterior mean' },
    { x: grid, y: best, name: 'true function', dash: 'dashed' as const },
  ]
  const rows = points([{ x: data.x, y: data.y, name: 'rows', colour: 'fg', size: 6 }], { mode })
  return cartesian([band([area], { mode }), lines(curves, { mode }), rows], {
    mode,
    x: { label: 'x' },
    y: { label: 'y' },
  })
}
// endregion
