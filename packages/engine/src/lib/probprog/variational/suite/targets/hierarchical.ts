/**
 * The hierarchical target: the radon regression, log radon in houses nested in counties with a varying intercept per county, a
 * common floor effect and two scales (ten coordinates). The scales are positive and skewed and the intercepts are tied to the
 * scale between them, so the posterior sits between the Gaussian targets and the funnels. The reference is a quadrature over
 * the two scales, with the location parameters conditionally Gaussian given them.
 */

import { radon } from '../../../models/hierarchical.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const radonTarget: ViTarget = defineViTarget({
  name: 'radon-counties',
  difficulty: 'hierarchical',
  title: 'Radon, varying intercepts by county',
  summary:
    'Log radon in houses nested in counties: a varying intercept per county, a common floor effect and two scales. The location parameters are conditionally Gaussian given the scales.',
  tags: ['hierarchical', 'regression', 'varying-intercepts', 'quadrature'],
  model: radon,
  dimension: 10,
  budget: 2,
  tolerance: viTolerance(
    'loose',
    'a scale parameter and the effects tied to it: the audit measured mean errors of 0.4 to 0.7 and sd ratios of 0.5 to 1.2 for the guides that fit it',
  ),
  expect: [
    {
      settings: { families: ['laplace'] },
      ends: 'diverged',
      reason:
        'the centred hierarchy has no mode: as the scale of the county intercepts goes to 0 they are tied to their mean and the log density grows without bound, so the optimiser runs to a log scale of about -14 and the curvature there is singular; the library flags the run instead of giving a covariance of 1e-30',
    },
  ],
  reference: {
    kind: 'quadrature',
    source:
      'the posterior of the two scales on a grid, the location parameters conditionally Gaussian given them (a law-of-total-variance marginal)',
  },
})

/** The targets of the `hierarchical` difficulty. */
export const hierarchicalTargets: readonly ViTarget[] = [radonTarget]
