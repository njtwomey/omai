/**
 * The targets whose posterior is a funnel: a scale that depends on a location, so the density is wide where the scale is large
 * and a needle where it is small. Eight schools in its centred and non-centred forms (the hierarchical model of Rubin 1981,
 * quadrature over the two hyperparameters as the reference) and Neal's funnel in both forms (the marginals are analytic). The
 * centred forms are the hard ones for a Gaussian guide, which cannot be wide at one end and narrow at the other; the
 * non-centred forms remove the funnel from the density and a Gaussian guide is nearly exact on them.
 */

import { funnelCentred, funnelNonCentred } from '../../../models/geometry.ts'
import { eightSchoolsCentred, eightSchoolsNonCentred } from '../../../models/schools.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const centredSchools: ViTarget = defineViTarget({
  name: 'eight-schools-centred',
  difficulty: 'funnel',
  title: 'Eight schools, centred',
  summary:
    'The effects of eight coaching programmes, theta_j ~ N(mu, tau^2) with the effects themselves as the latents: when tau is small the effects are tied together and the posterior is a funnel in (tau, theta).',
  tags: ['funnel', 'hierarchical', 'centred', 'quadrature'],
  model: eightSchoolsCentred,
  dimension: 10,
  budget: 2,
  tolerance: viTolerance(
    'loose',
    'a funnel: a Gaussian guide keeps the location and loses the spread of tau and the effects; the audit measured mean errors near 0.9 and sd ratios from 0.3 to 1.1 for every guide',
  ),
  expect: [
    {
      settings: {},
      deviation: { shows: { sdRatioBelow: 0.5, meanErrorAbove: 0.5 }, within: { meanErrorBelow: 2.5 } },
      reason:
        'a funnel: the spread of the effects depends on tau, so no Gaussian is wide where tau is large and narrow where it is small; every fit has the mean of mu or tau about one reference sd off and some sd a fraction of the reference (the audit measured mean errors of 0.9 to 1.0 and sd ratios of 0.1 to 1.1)',
    },
    {
      settings: { families: ['point', 'laplace'] },
      ends: 'diverged',
      reason:
        'the mode of the centred hierarchy is at tau = 0: as tau goes to 0 the effects are tied to mu and the log density grows without bound, so a point mass or a Laplace fit has no mode to find; the fit runs into the neck and the library flags it instead of giving a point',
    },
  ],
  reference: {
    kind: 'quadrature',
    source:
      'the posterior of the two hyperparameters on a grid (the effects are conditionally normal given them), the evidence by the same rule',
  },
})

const nonCentredSchools: ViTarget = defineViTarget({
  name: 'eight-schools-non-centred',
  difficulty: 'funnel',
  title: 'Eight schools, non-centred',
  summary:
    'The same model with theta_j = mu + tau z_j and standard normal z_j as the latents: the funnel leaves the density and a Gaussian guide is a good fit for (mu, tau, z).',
  tags: ['funnel', 'hierarchical', 'non-centred', 'quadrature'],
  model: eightSchoolsNonCentred,
  dimension: 10,
  budget: 2,
  tolerance: viTolerance(
    'loose',
    'tau is positive and skewed, so a Gaussian on its logarithm is close and not exact (the audit measured mean errors up to 0.3 and sd ratios of 0.65 to 0.93)',
  ),
  expect: [
    {
      settings: { families: ['laplace'] },
      deviation: { shows: { meanErrorAbove: 3 }, within: { meanErrorBelow: 30, sdRatioCeiling: 40 } },
      reason:
        "the mode of the joint density over (mu, tau, z) is not the mode of the marginal of tau: with the effects free to follow tau the log density is nearly flat in log tau towards large tau (the joint mode is at tau of about 28 against a posterior mean of 3.6), so the Gaussian in log tau is wide and exp of it is a lognormal with a mean and an sd far above the posterior's",
    },
    {
      settings: { kinds: ['svgd'] },
      deviation: { shows: { meanErrorAbove: 3 }, within: { meanErrorBelow: 10, sdRatioCeiling: 20 } },
      reason:
        'the joint density over (mu, log tau, z) has its mode at tau of about 28 (a posterior mean of 3.6), and fifty particles in ten dimensions repel too weakly to spread over the marginal: at 600 steps they sit around that mode (tau has a mean of 17 and an sd of 28 against 3.6 and 3.2; one particle is the mode, tau of 29), and three hundred particles come to a mean of 7 and an sd of 14 with mu right to a tenth of a reference sd, so more particles help and the cell is a property of the method at the matrix budget',
    },
  ],
  reference: {
    kind: 'quadrature',
    source:
      'the posterior of the two hyperparameters on a grid; compared on mu and tau (the effects are derived quantities)',
  },
})

const centredFunnel: ViTarget = defineViTarget({
  name: 'neal-funnel-centred',
  difficulty: 'funnel',
  title: "Neal's funnel, centred",
  summary:
    'v ~ N(0, 9) and nine coordinates x_i ~ N(0, e^v): the density is a funnel, a needle for small v and wide for large v. The marginal of every x_i has sd exp(9/4) = 9.5.',
  tags: ['funnel', 'centred', 'density', 'analytic', 'hierarchical-prior'],
  model: funnelCentred,
  dimension: 10,
  tolerance: viTolerance('loose', 'a funnel: no Gaussian is both wide at the mouth and narrow at the neck'),
  expect: [
    {
      settings: {},
      deviation: { shows: { sdRatioBelow: 0.5 }, within: { meanErrorBelow: 1.2 } },
      reason:
        'a funnel: the coordinates are wide where v is large and a needle where it is small, so a Gaussian fit has an sd of 0.05 to 0.3 of the marginal one (the audit measured 0.1 to 0.15 for the mean-field guide)',
    },
    {
      settings: { families: ['point'] },
      deviation: { shows: { sdRatioBelow: 0.05 }, within: { meanErrorBelow: 5 } },
      reason:
        'the mode of a funnel is in the neck, where the density is unbounded, so a point mass runs to small v (a mode is not a mean)',
    },
    {
      settings: { families: ['laplace'] },
      ends: 'diverged',
      reason:
        'the mode of a funnel is in the neck: the log density is unbounded (or a spike of vanishing width) towards small v, so the curvature at the point the optimiser reaches is singular and the Laplace fit has no Gaussian to give; the library flags the run instead of giving a covariance of 1e-30',
    },
    {
      settings: { kinds: ['svgd'] },
      deviation: { shows: { sdRatioBelow: 0.05 }, within: { meanErrorBelow: 3 } },
      reason:
        'the particles of Stein variational gradient descent run into the neck, where the density is highest, and the median heuristic sets the bandwidth from their own spread, which shrinks with them (a squared length scale of 1.7 at the end): v has a mean of -5.7 and an sd of 2.6 against 0 and 3, and the coordinates an sd of 0.13 against 9.5 (a ratio of 0.013); with the bandwidth fixed at 20 the same fit has a mean error of 0.43 and sd ratios of 0.06 to 0.36, the funnel deviation of the other fits, and more particles (300 at 600 steps) do not change it (mean error 1.3, sd ratio 0.02)',
    },
  ],
  reference: {
    kind: 'analytic',
    source:
      'v is normal exactly and x_i given v is normal with variance e^v: a scale mixture with mean 0 and sd exp(9/4), its CDF the empirical one of 100,000 iid draws of the exact sampler',
  },
})

const nonCentredFunnel: ViTarget = defineViTarget({
  name: 'neal-funnel-non-centred',
  difficulty: 'funnel',
  title: "Neal's funnel, non-centred",
  summary:
    'The same law with x_i = e^(v/2) z_i: the density is independent normals (v, z), so a mean-field Gaussian guide is exact for them; the derived x_i are not compared (they have no site of the guide).',
  tags: ['funnel', 'non-centred', 'density', 'analytic'],
  model: funnelNonCentred,
  quantities: ['v'],
  dimension: 10,
  tolerance: viTolerance('family', 'v is normal and independent of z: the guide family contains the posterior'),
  expect: [],
  reference: { kind: 'analytic', source: 'v is N(0, 9) exactly' },
})

/** The targets of the `funnel` difficulty. */
export const funnelTargets: readonly ViTarget[] = [centredSchools, nonCentredSchools, centredFunnel, nonCentredFunnel]
