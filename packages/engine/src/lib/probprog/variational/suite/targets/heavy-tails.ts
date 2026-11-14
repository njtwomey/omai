/**
 * The targets with heavy tails: the location of Student t readings with outliers (a unimodal posterior with a heavier tail than
 * a normal), the location of Cauchy readings from two clusters (several humps: a Cauchy likelihood is not log-concave) and a
 * Student t density on its own (a marginal with no fourth moment to fit). A Gaussian guide has the wrong tails on all three; the
 * targets say how far off its first two moments may be. References are quadrature of the one-dimensional posterior and the
 * closed form of the Student t.
 */

import { studentT } from '../../../../dists/index.ts'
import type { Key } from '../../../../random/index.ts'
import { dists as d, defineModel } from '../../../model/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { gridTruth } from '../../../models/truth.ts'
import { distributionOracle } from '../../../validation/index.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { noData } from './_shared.ts'

const T_READINGS = [-0.4, 0.1, 0.5, 0.8, 1.1, 1.3, 1.6, 2.1, 7.5]

const studentLocation = defineBenchmark({
  name: 'student-t-location-model',
  title: 'Location of Student t readings with an outlier',
  description:
    'Nine readings with one far outlier, modelled by a Student t with 3 degrees of freedom around an unknown location under a N(0, 25) prior.',
  tags: ['heavy-tails', 'student-t', 'robust', 'one-dimensional', 'quadrature'],
  references: ['Gelman et al., Bayesian Data Analysis, 3rd ed., chapter 17 (robust inference with the t distribution)'],
  definition: defineModel('student-t-location', (m) => {
    const y = m.data('y', { dims: ['obs'], role: 'response' })
    const mu = m.latent('mu', d.normal(0, 5), { doc: 'the location' })
    m.observe('y', d.studentT(3, mu, 1), y)
  }),
  generate: (_key: Key) => ({ data: { y: T_READINGS }, generating: {} }),
  truth: (data) => gridTruth(studentLocation.program(data), { points: 201, maxRefinements: 1 }),
  plans: () => [],
})

const CAUCHY_READINGS = [-6.4, -5.9, 0.3, 5.6, 6.2]

const cauchyLocation = defineBenchmark({
  name: 'cauchy-location-model',
  title: 'Location of Cauchy readings from separate clusters',
  description:
    'Five readings, two near -6, one near 0 and two near 6, modelled by a Cauchy around an unknown location under a N(0, 100) prior: a posterior with several humps.',
  tags: ['heavy-tails', 'cauchy', 'multimodal', 'one-dimensional', 'quadrature'],
  references: [
    'Gelman et al., Bayesian Data Analysis, 3rd ed., chapter 3 (the Cauchy location likelihood is not log-concave)',
  ],
  definition: defineModel('cauchy-location', (m) => {
    const y = m.data('y', { dims: ['obs'], role: 'response' })
    const mu = m.latent('mu', d.normal(0, 10), { doc: 'the location' })
    m.observe('y', d.cauchy(mu, 1), y)
  }),
  generate: (_key: Key) => ({ data: { y: CAUCHY_READINGS }, generating: {} }),
  truth: (data) => gridTruth(cauchyLocation.program(data), { points: 401, maxRefinements: 1 }),
  plans: () => [],
})

const DF = 4

const studentDensity = defineBenchmark({
  name: 'student-t-density-model',
  title: 'A Student t density',
  description: `A single latent with a Student t density with ${DF} degrees of freedom: heavy tails and no fourth moment.`,
  tags: ['heavy-tails', 'student-t', 'one-dimensional', 'density', 'exact'],
  references: ['the Student t distribution'],
  target: 'density',
  definition: defineModel('student-t-density', (m) => {
    m.latent('x', d.studentT(DF, 0, 1), { doc: 'the heavy-tailed variable' })
  }),
  generate: (_key: Key) => noData({ df: DF }),
  truth: () => ({
    kind: 'exact',
    source: `the marginal is the Student t with ${DF} degrees of freedom: its CDF and quantile function are closed forms`,
    marginals: { x: distributionOracle('x', studentT(DF, 0, 1)) },
  }),
  plans: () => [],
})

const studentTarget: ViTarget = defineViTarget({
  name: 'student-t-location',
  difficulty: 'heavy-tails',
  title: 'Location of Student t readings with an outlier',
  summary:
    'Nine readings, eight near 1 and one at 7.5, under a t likelihood with 3 degrees of freedom: the posterior of the location is unimodal with a heavier right tail than a normal.',
  tags: ['heavy-tails', 'student-t', 'robust', 'one-dimensional'],
  model: studentLocation,
  dimension: 1,
  tolerance: viTolerance(
    'gaussian-like',
    'the posterior is unimodal and close to a normal in its first two moments; the tail is what differs',
  ),
  expect: [],
  reference: { kind: 'quadrature', source: 'the posterior density of the location on a grid of 201 points' },
})

const cauchyTarget: ViTarget = defineViTarget({
  name: 'cauchy-location',
  difficulty: 'heavy-tails',
  title: 'Location of Cauchy readings from separate clusters',
  summary:
    'Five readings, two near -6, one near 0 and two near 6, under a Cauchy likelihood: the likelihood is not log-concave, so the posterior of the location has a hump at each cluster and a Gaussian fits one of them.',
  tags: ['heavy-tails', 'cauchy', 'multimodal', 'one-dimensional'],
  model: cauchyLocation,
  dimension: 1,
  tolerance: viTolerance(
    'coarse',
    'a posterior with several humps: one Gaussian can match its location and spread only roughly',
  ),
  expect: [
    {
      settings: { families: ['laplace'] },
      deviation: { shows: { sdRatioBelow: 0.5 }, within: { meanErrorBelow: 4, sdRatioFloor: 0.03 } },
      reason:
        'the likelihood is not log-concave, so the posterior has a hump at each cluster: the mode the optimiser reaches is the top of one hump, and the Gaussian of its curvature (an sd ratio of 0.12) describes that hump only',
    },
  ],
  reference: { kind: 'quadrature', source: 'the posterior density of the location on a grid of 401 points' },
})

const densityTarget: ViTarget = defineViTarget({
  name: 'student-t-density',
  difficulty: 'heavy-tails',
  title: 'A Student t density',
  summary: `A latent with a Student t density with ${DF} degrees of freedom: symmetric, so a Gaussian has the right mean, and its variance is matched only by a guide that is too wide in the centre.`,
  tags: ['heavy-tails', 'student-t', 'one-dimensional', 'exact'],
  model: studentDensity,
  dimension: 1,
  tolerance: viTolerance(
    'skewed',
    'a Gaussian that matches the mean and variance of a t with 4 degrees of freedom is narrower than it at the centre; a guide fitted by the ELBO is mode-seeking and narrower still',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source: 'the Student t with 4 degrees of freedom: closed-form moments, CDF and quantile function',
  },
})

/** The targets of the `heavy-tails` difficulty. */
export const heavyTailTargets: readonly ViTarget[] = [studentTarget, cauchyTarget, densityTarget]
