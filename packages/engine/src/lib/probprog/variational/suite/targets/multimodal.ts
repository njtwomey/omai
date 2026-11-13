/**
 * The targets with several modes: two equal Gaussian modes in two dimensions and the Gaussian mixture with exchangeable
 * components, where the likelihood does not tell the labels apart and the posterior has a mode for each relabelling. A guide
 * fitted by the ELBO is mode-seeking and takes one mode, so the targets ask only about quantities that do not depend on the
 * labels, as far as there are any: the two coordinates of the equal-mode density (each is the even mixture of two normals, and a
 * fit in one mode has mean error near 1 and an sd ratio near 0.3), and the sorted component means of the mixture (the same in
 * every mode, so a fit in one mode can be exact on them).
 */

import { bimodal } from '../../../models/geometry.ts'
import { gaussianMixture } from '../../../models/mixture.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'

const twoModes: ViTarget = defineViTarget({
  name: 'two-modes-2d',
  difficulty: 'multimodal',
  title: 'Two equal Gaussian modes in two dimensions',
  summary:
    'An even mixture of two unit Gaussians at (-3, -3) and (3, 3), written with a discrete component. Each coordinate is the even mixture of N(-3, 1) and N(3, 1): mean 0, sd 3.16. A fit in one mode has the wrong mean and about a third of the spread.',
  tags: ['multimodal', 'discrete-latent', 'two-dimensional', 'analytic'],
  model: bimodal,
  dimension: 2,
  tolerance: viTolerance('loose', 'only a guide that puts mass on both modes can be right'),
  expect: [
    {
      settings: {},
      deviation: { shows: { sdRatioBelow: 0.5 }, within: { meanErrorBelow: 1.6 } },
      reason:
        'a guide fitted by the ELBO is mode-seeking: it takes one of the two modes, so its mean is 3 off (about one reference sd, 3.16) and its sd is a third of the reference (the audit measured mean errors of 0.87 to 0.97 and sd ratios near 0.3 for every one-Gaussian guide; only the mixture guide with enumeration can hold both)',
    },
  ],
  reference: {
    kind: 'analytic',
    source: 'each coordinate is the even mixture of N(-3, 1) and N(3, 1): a closed-form normal mixture CDF',
  },
})

const labelInvariantMixture: ViTarget = defineViTarget({
  name: 'gaussian-mixture-sorted-means',
  difficulty: 'multimodal',
  title: 'Gaussian mixture, the sorted component means',
  summary:
    'Two exchangeable normal components with known weights and unknown means: the posterior has a mode for each labelling. The raw means have two modes, so only the sorted means mu(1) < mu(2), which every mode shares, are compared.',
  tags: ['multimodal', 'label-switching', 'discrete-latent', 'quadrature'],
  model: gaussianMixture,
  quantities: ['mu(1)', 'mu(2)'],
  dimension: 2,
  tolerance: viTolerance(
    'gaussian-like',
    'in one mode the sorted means are the means of a unimodal posterior that is nearly normal (the audit measured mean errors of 0.07 and 0.04 and sd ratios near 0.9 for the plain SVI method)',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source:
      'the posterior of the two means on a two-dimensional grid with the labels summed out; the sorted means are its order statistics (one mode, mirrored)',
  },
})

/** The targets of the `multimodal` difficulty. */
export const multimodalTargets: readonly ViTarget[] = [twoModes, labelInvariantMixture]
