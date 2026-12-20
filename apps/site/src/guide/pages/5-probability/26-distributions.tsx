import { laplace, normal, studentT } from 'omai-engine/dists'
import { mixture } from 'omai-engine/dists/compose'
import { linspace } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Distributions',
  lede: 'Densities, probabilities, quantiles and samples, with the same methods for every family.',
  body: [
    '`omai-engine/dists` has the continuous and discrete families of scipy.stats and torch.distributions, multivariate ones (the multivariate normal, Dirichlet, Wishart, LKJ), and ways to build new ones: mixtures, transforms by bijectors, truncation, censoring, products of independent parts, and conditionals p(y | x). Every distribution has `logProb`, `cdf`, `ppf`, `sample`, `mean`, `variance` and `entropy`, and parameters that take tensors, so a batch of distributions is one object.',
    'Densities and samples are differentiable where the family allows (`rsample`), which is what variational inference and the probabilistic programs build on.',
    'Below, four distributions with mean near 0 are drawn on one axis: a normal, a Student t with 2 degrees of freedom, a Laplace, and a mixture of two normals.',
  ],
  reading: [
    "The Student t and the Laplace put more mass in the tails than the normal; the t's tails fall slowest, like a power of x. The mixture has two modes, which no single family here has.",
  ],
  api: ['dists', 'dists/compose'],
  examples: ['dists/bijectors'],
  next: [
    'Draw the `cdf` of each instead of the density.',
    'Sample 1000 values from the mixture and draw their histogram over its density.',
    'Make a batch: `normal([0, 1, 2], 1)` is three normals in one object.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const x = linspace(-5, 5, 400)
  // Two normals, weighted 0.4 and 0.6, make a mixture.
  const weights = { probs: [0.4, 0.6] }
  const twoModes = mixture(weights, [normal(-1.5, 0.6), normal(1, 0.8)])
  const families = [
    { name: 'normal(0, 1)', dist: normal(0, 1) },
    { name: 'Student t(2)', dist: studentT(2) },
    { name: 'Laplace(0, 1)', dist: laplace(0, 1) },
    { name: 'mixture', dist: twoModes },
  ]
  const curves = families.map(({ name, dist }) => ({ x, y: dist.prob(x), name }))
  return cartesian([lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'density' } })
}
// endregion
