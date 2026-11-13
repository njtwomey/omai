/**
 * The targets with a constrained parameter, whose support the guide must respect: a probability on the unit interval (the
 * coin), a positive scale (the sd of normal readings) and a point on the simplex (the probabilities of four categories). A
 * Gaussian guide works on an unconstrained scale (the logit, the logarithm, a stick-breaking transform) and pushes it onto the
 * support, so it keeps the location and loses some skew: the posteriors are a beta, an inverse-chi-like law and a Dirichlet,
 * and the references are the closed forms and a quadrature.
 */

import type { Key } from '../../../../random/index.ts'
import { dists as d, defineModel } from '../../../model/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { betaBernoulli } from '../../../models/conjugate.ts'
import { gridTruth } from '../../../models/truth.ts'
import { dirichletCategorical } from '../../../validation/index.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const SCALE_READINGS = [0.4, -1.3, 0.9, 2.1, -0.6, 1.5, -2.4, 0.2]

const scaleModel = defineBenchmark({
  name: 'positive-scale-model',
  title: 'The sd of normal readings',
  description:
    'Eight readings from a zero-mean normal with an unknown sd under a half-normal prior: a posterior on the positive axis with a long right tail.',
  tags: ['constrained', 'positive', 'scale', 'skewed', 'one-dimensional', 'quadrature'],
  references: ['Gelman (2006), Prior distributions for variance parameters in hierarchical models'],
  definition: defineModel('positive-scale', (m) => {
    const y = m.data('y', { dims: ['obs'], role: 'response' })
    const sigma = m.latent('sigma', d.halfNormal(2), { doc: 'the sd of the readings' })
    m.observe('y', d.normal(0, sigma), y)
  }),
  generate: (_key: Key) => ({ data: { y: SCALE_READINGS }, generating: {} }),
  truth: (data) => gridTruth(scaleModel.program(data), { points: 401, maxRefinements: 1 }),
  plans: () => [],
})

const SIMPLEX_PRIOR = [1, 1, 1, 1]
const SIMPLEX_LABELS = [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 3, 0, 1, 1]

const simplexModel = defineBenchmark({
  name: 'simplex-dirichlet-model',
  title: 'Probabilities of four categories',
  description:
    'Fourteen labels from four categories with a flat Dirichlet prior on their probabilities: the posterior is a Dirichlet on the simplex.',
  tags: ['constrained', 'simplex', 'dirichlet', 'discrete-data', 'exact'],
  references: ['Gelman et al., Bayesian Data Analysis, 3rd ed., section 3.4 (the multinomial model)'],
  definition: defineModel('simplex-dirichlet', (m) => {
    const y = m.data('y', { dims: ['obs'], support: 'index', role: 'response' })
    const p = m.latent('p', d.dirichlet(SIMPLEX_PRIOR), { doc: 'the probabilities of the categories' })
    m.observe('y', d.categorical({ probs: p }), y)
  }),
  generate: (_key: Key) => ({ data: { y: SIMPLEX_LABELS }, generating: {} }),
  truth: (data) => {
    const exact = dirichletCategorical({ alpha: SIMPLEX_PRIOR, y: data.data['y'] as number[] })
    return {
      kind: 'exact',
      source:
        'the Dirichlet(alpha + counts) posterior and its evidence; each probability has the beta marginal Beta(a_k, sum a - a_k)',
      logEvidence: exact.logEvidence,
      marginals: Object.fromEntries(exact.oracles('p').map((o) => [o.name, o])),
    }
  },
  plans: () => [],
})

const coin: ViTarget = defineViTarget({
  name: 'beta-bernoulli-coin',
  difficulty: 'constrained',
  title: 'The bias of a coin',
  summary:
    'Twenty flips and a Beta(2, 2) prior on the probability of heads: a beta posterior on the unit interval, skewed, so a normal on the logit is close and not exact.',
  tags: ['constrained', 'bounded', 'unit-interval', 'conjugate', 'skewed', 'one-dimensional', 'exact'],
  model: betaBernoulli,
  dimension: 1,
  tolerance: viTolerance(
    'skewed',
    'a beta posterior seen through a normal on its logit: the location is right and the skew is lost',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source: 'the Beta(a + k, b + n - k) posterior and the beta-function evidence (probprog/validation/exact.ts)',
  },
})

const positiveScale: ViTarget = defineViTarget({
  name: 'positive-scale',
  difficulty: 'constrained',
  title: 'The sd of normal readings',
  summary:
    'Eight readings from N(0, sigma^2) under a half-normal prior on sigma: the posterior of sigma lives on the positive axis and is skewed to the right, so a normal on log sigma keeps the location and loses the tail.',
  tags: ['constrained', 'positive', 'scale', 'skewed', 'one-dimensional'],
  model: scaleModel,
  dimension: 1,
  tolerance: viTolerance(
    'gaussian-like',
    'a skewed posterior on the positive axis seen through a normal on its logarithm',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source: 'the posterior density of sigma on a grid of 401 points with one refinement',
  },
})

const simplex: ViTarget = defineViTarget({
  name: 'simplex-dirichlet',
  difficulty: 'constrained',
  title: 'The probabilities of four categories',
  summary:
    'Fourteen labels from four categories under a flat Dirichlet prior: the posterior is Dirichlet(1 + counts) on the simplex, with a beta marginal for each probability, and the guide works on an unconstrained transform of three free coordinates.',
  tags: ['constrained', 'simplex', 'dirichlet', 'three-dimensional', 'exact'],
  model: simplexModel,
  dimension: 3,
  tolerance: viTolerance(
    'skewed',
    'the probabilities are negatively dependent (they sum to one) and skewed near the boundary; a Gaussian on a stick-breaking transform keeps the location and loses part of the spread',
  ),
  expect: [],
  reference: {
    kind: 'exact',
    source:
      'the Dirichlet(alpha + counts) posterior: each probability has a beta marginal (probprog/validation/exact.ts)',
  },
})

/** The targets of the `constrained` difficulty. */
export const constrainedTargets: readonly ViTarget[] = [coin, positiveScale, simplex]
