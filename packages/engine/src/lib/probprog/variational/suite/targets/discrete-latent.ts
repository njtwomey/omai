/**
 * The targets with a discrete latent variable the guide must sum out or enumerate: the Gaussian mixture with ordered means
 * (a label per row, the labels summed out exactly by the reference), the clutter problem (an inlier flag per observation, a
 * bimodal location) and the truncated stick-breaking mixture (the weights of a Dirichlet-process style mixture, a label per
 * row). A mean-field ELBO that does not enumerate the labels is wrong on them, which the estimator's own check says.
 */

import { clutterProblem } from '../../../models/clutter.ts'
import { gaussianMixtureOrdered } from '../../../models/mixture.ts'
import { stickBreakingMixture } from '../../../models/nonparametric.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const orderedMixture: ViTarget = defineViTarget({
  name: 'gaussian-mixture-ordered',
  difficulty: 'discrete-latent',
  title: 'Gaussian mixture with ordered means',
  summary:
    'Two normal components with known weights, unknown means with mu_0 < mu_1 (so the labelling is fixed) and a label per row: forty rows, the labels summed out by the reference.',
  tags: ['discrete-latent', 'mixture', 'enumeration', 'ordered', 'quadrature'],
  model: gaussianMixtureOrdered,
  dimension: 2,
  tolerance: viTolerance(
    'loose',
    'the posterior of the two ordered means is unimodal and close to a normal, but the sd ratios of the guides that sum the labels out are 0.6 to 1.4 (the audit measured 0.63 to 1.36 at 1500 steps)',
  ),
  expect: [
    {
      settings: { optimisers: ['sgd'] },
      deviation: { shows: { meanErrorAbove: 1.5 }, within: { meanErrorBelow: 12 } },
      reason:
        'plain SGD has no step size of its own: at 0.01 the steps are too large for the stiff direction of the two means and the fit ends 8 reference sds off at the budget (a rate of 3e-3 ends 1.6 off and 1e-3 has not settled), so a fixed rate of 0.01 measures that rate; an adaptive optimiser needs no such tuning',
    },
  ],
  reference: {
    kind: 'quadrature',
    source: 'the posterior of the two ordered means on a two-dimensional grid with the labels summed out',
  },
})

const clutter: ViTarget = defineViTarget({
  name: 'clutter-problem',
  difficulty: 'discrete-latent',
  title: 'The clutter problem',
  summary:
    "Minka's robust location: twelve observations, seven near 2 and five near 8, each an inlier of the location or wide clutter. The posterior of the location has two modes, the one near 8 higher.",
  tags: ['discrete-latent', 'robust', 'multimodal', 'one-dimensional', 'quadrature'],
  model: clutterProblem,
  dimension: 1,
  tolerance: viTolerance('coarse', 'two modes: one Gaussian matches the location and spread only roughly'),
  expect: [
    {
      settings: {},
      deviation: { shows: { sdRatioBelow: 0.5 }, within: { meanErrorBelow: 2 } },
      reason:
        'the posterior of the location has two modes and one Gaussian takes one of them: the mean is 1.5 reference sds from the posterior mean and the sd is a fifth of the reference (the audit measured an sd ratio of 0.2 for the mean-field guide)',
    },
  ],
  reference: {
    kind: 'quadrature',
    source: 'the one-dimensional posterior of the location on a grid of 12,001 points with the inlier flags summed out',
  },
})

const stickBreaking: ViTarget = defineViTarget({
  name: 'stick-breaking-mixture',
  difficulty: 'discrete-latent',
  title: 'Truncated stick-breaking mixture',
  summary:
    'The weights of a Dirichlet-process style mixture truncated at four known components: three beta breaks on the unit cube, coupled through the weights, and a label per row summed out by the reference.',
  tags: ['discrete-latent', 'mixture', 'nonparametric', 'constrained', 'quadrature'],
  model: stickBreakingMixture,
  dimension: 3,
  tolerance: viTolerance(
    'loose',
    'the breaks are bounded, skewed and coupled; a Gaussian on their logits keeps the location and loses part of the spread',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source:
      'a midpoint rule with 60 nodes per axis on the unit cube for the three breaks, the component labels summed out exactly',
  },
})

/** The targets of the `discrete-latent` difficulty. */
export const discreteLatentTargets: readonly ViTarget[] = [orderedMixture, clutter, stickBreaking]
