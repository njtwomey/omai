/**
 * The targets with a discrete latent variable the guide must sum out or enumerate: the Gaussian mixture with ordered means
 * (a label per row, the labels summed out exactly by the reference), the clutter problem (an inlier flag per observation, a
 * bimodal location) and the truncated stick-breaking mixture (the weights of a Dirichlet-process style mixture, a label per
 * row). A mean-field ELBO that does not enumerate the labels is wrong on them, which the estimator's own check says. The fourth
 * is a small mixture whose labels are the point: six observations around a common unknown shift, each from one of two
 * components a known distance either side of it, the labels summed out of the posterior of the shift in closed form and the
 * posterior probability of each label read off the same grid. The settings that carry a guide of their own for the discrete
 * sites (`autoDiscrete`) are compared on the labels as well as on the shift; the others enumerate the labels inside the model
 * and have no draws of them, so they are compared on the shift.
 */

import { normal as drawNormal, uniform as drawUniform, foldIn, type Key } from '../../../../random/index.ts'
import { add, arange, div, mul, toFlat } from '../../../../tensor/index.ts'
import * as d from '../../../model/dists/index.ts'
import { defineModel, ops } from '../../../model/index.ts'
import { defineBenchmark } from '../../../models/benchmark.ts'
import { clutterProblem } from '../../../models/clutter.ts'
import { pmfOracle } from '../../../models/discrete-truth.ts'
import { gaussianMixtureOrdered } from '../../../models/mixture.ts'
import { stickBreakingMixture } from '../../../models/nonparametric.ts'
import { type MarginalOracle, weightedOracle } from '../../../validation/index.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { coordinates } from './_shared.ts'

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

const LABEL_ROWS = 6
const LABEL_OFFSET = 1
const LABEL_SD = 1
const LABEL_SHIFT = 0.3
const GRID = 4001

function generateLabels(key: Key): { readonly y: number[]; readonly label: number[] } {
  const u = toFlat(drawUniform(foldIn(key, 0), [LABEL_ROWS]))
  const e = toFlat(drawNormal(foldIn(key, 1), [LABEL_ROWS]))
  const label = Array.from(u, (v) => (v < 0.5 ? 0 : 1))
  return {
    label,
    y: label.map((l, i) => LABEL_SHIFT + (l === 1 ? LABEL_OFFSET : -LABEL_OFFSET) + LABEL_SD * (e[i] ?? 0)),
  }
}

const normalDensity = (y: number, mean: number): number =>
  Math.exp(-0.5 * ((y - mean) / LABEL_SD) ** 2) / (LABEL_SD * Math.sqrt(2 * Math.PI))

const mixtureLabels = defineBenchmark({
  name: 'mixture-labels-model',
  title: 'The labels of a small mixture',
  description:
    'Six observations around an unknown shift with a N(0, 1) prior, each from a normal component one to the right or to the left of it, with its label a latent Bernoulli: the posterior of the shift and of each label is a one-dimensional quadrature with the labels summed out.',
  tags: ['discrete-latent', 'mixture', 'enumeration', 'quadrature'],
  references: [
    'Bishop (2006), Pattern Recognition and Machine Learning, section 9.2 (mixtures of Gaussians, the responsibilities)',
  ],
  definition: defineModel('mixture-labels', (b) => {
    const row = b.range('row')
    const y = b.data('y', { dims: [row], role: 'response' })
    const shift = b.latent('shift', d.normal(0, 1), { doc: 'the common shift of the two components' })
    const z = b.latent('z', d.bernoulli({ probs: 0.5 }), { dims: [row], doc: 'the component of each observation' })
    b.observe('y', d.normal(shift.add(ops.where(z.gt(0.5), LABEL_OFFSET, -LABEL_OFFSET)), LABEL_SD), y)
  }),
  generate: (key: Key) => {
    const { y, label } = generateLabels(key)
    return { data: { y }, generating: { shift: LABEL_SHIFT, label, offset: LABEL_OFFSET } }
  },
  truth: (data) => {
    const y = data.data['y'] as number[]
    const grid = toFlat(add(mul(div(arange(GRID), GRID - 1), 16), -8))
    // the posterior of the shift with the labels summed out, and the responsibility of each row at each shift
    const responsibility = (v: number, g: number): number => {
      const right = normalDensity(v, g + LABEL_OFFSET)
      return right / (right + normalDensity(v, g - LABEL_OFFSET))
    }
    const logw = Float64Array.from(
      grid,
      (g) =>
        -0.5 * g * g -
        0.5 * Math.log(2 * Math.PI) +
        y.reduce(
          (a, v) => a + Math.log(0.5 * normalDensity(v, g + LABEL_OFFSET) + 0.5 * normalDensity(v, g - LABEL_OFFSET)),
          0,
        ),
    )
    const max = Math.max(...logw)
    const w = Float64Array.from(logw, (v) => Math.exp(v - max))
    const total = w.reduce((a, v) => a + v, 0)
    const step = 16 / (GRID - 1)
    const marginals: Record<string, MarginalOracle> = { shift: weightedOracle('shift', grid, w) }
    coordinates('z', y.length).forEach((q, i) => {
      const p = w.reduce((a, wi, k) => a + (wi / total) * responsibility(y[i] as number, grid[k] as number), 0)
      marginals[q] = pmfOracle(q, [0, 1], [1 - p, p])
    })
    return {
      kind: 'quadrature',
      source: `a grid of ${GRID} values of the shift over [-8, 8] (spacing ${step.toFixed(4)}): the prior times the six mixture densities with the labels summed out in closed form; the probability of each label is its responsibility averaged over that posterior; the evidence is the trapezoid integral`,
      logEvidence: max + Math.log(total * step),
      marginals,
    }
  },
  plans: () => [],
})

const labels: ViTarget = defineViTarget({
  name: 'mixture-labels',
  difficulty: 'discrete-latent',
  title: 'The labels of a small mixture',
  summary:
    'Six observations around an unknown shift, each from one of two components a known distance either side of it: the posterior of the shift has the labels summed out in closed form and the probability of each label is a one-dimensional quadrature. The guides with a discrete family of their own are compared on the labels as well as on the shift.',
  tags: ['discrete-latent', 'mixture', 'enumeration', 'quadrature'],
  model: mixtureLabels,
  quantities: ['shift', ...coordinates('z', LABEL_ROWS)],
  dimension: 1,
  tolerance: viTolerance(
    'loose',
    'a one-dimensional posterior of the shift that is close to a normal, and label probabilities that a factorised guide holds up to the dependence between the labels through the shift',
  ),
  expect: [],
  reference: {
    kind: 'quadrature',
    source:
      'a grid of 4001 values of the shift with the six labels summed out exactly; each label probability is the responsibility averaged over the grid posterior',
  },
})

/** The targets of the `discrete-latent` difficulty. */
export const discreteLatentTargets: readonly ViTarget[] = [orderedMixture, clutter, stickBreaking, labels]
