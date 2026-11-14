/**
 * The target whose posterior is over parameters that are not identified: a Bayesian neural network with three tanh units, whose
 * weights have a mode for every permutation and sign flip of the hidden units. The weights have no single-mode marginals, so
 * the target asks about what they determine, the network's output at five test inputs, and compares it with a stored long run of
 * NUTS. A guide over the weights fits one mode of many and is overconfident away from the data. The target also carries the data
 * of Bayes by Backprop (`external`), which fits the same network (three tanh units, N(0, 1) weights and biases, the known noise)
 * with a mean-field Gaussian on the weights and local reparameterisation, and is compared on the same function values.
 */

import { BNN_TEST_INPUTS, bayesianNeuralNetwork } from '../../../models/neural-network.ts'
import { defineViTarget, type ViTarget } from '../vi-target-types.ts'
import { viTolerance } from '../vi-tolerance.ts'
import { coordinates } from './_shared.ts'

const network: ViTarget = defineViTarget({
  name: 'bayesian-neural-network',
  difficulty: 'identifiability',
  title: 'Bayesian neural network, three tanh units',
  summary:
    'A one-input network with three tanh units and N(0, 1) weights fitted to sixteen points of a noisy sine with a gap: the weights are not identified (every permutation and sign flip of the units is a mode), so only the output at five test inputs is compared.',
  tags: ['identifiability', 'neural-network', 'multimodal', 'non-identifiable', 'stored-run'],
  model: bayesianNeuralNetwork,
  quantities: coordinates('fstar', BNN_TEST_INPUTS.length),
  dimension: 10,
  external: ['bayes-by-backprop'],
  tolerance: viTolerance(
    'coarse',
    'the outputs are functions of weights with many symmetric modes: a guide in one mode is overconfident away from the data (the audit measured mean errors of 1.1 to 2.5 reference sds for the plain guides)',
  ),
  expect: [
    {
      settings: { optimisers: ['sgd'] },
      ends: 'diverged',
      reason:
        'plain SGD has no step size of its own: the gradient of a network is large where the units are steep, so a rate of 0.01 is beyond twice the inverse curvature and the run is flagged diverged within four steps (rates of 1e-3 and below do not diverge and are still 1.1 to 1.6 reference sds off at the budget); an adaptive optimiser needs no such tuning',
    },
    {
      settings: { families: ['laplace'] },
      deviation: { shows: { sdRatioAbove: 1.5 }, within: { meanErrorBelow: 3, sdRatioCeiling: 15 } },
      reason:
        'the weights are not identified: the curvature at one mode is nearly flat along directions in which the function barely changes, so the Gaussian of the inverse Hessian is far too wide for the function values away from the data (an sd of up to 6 times the reference)',
    },
  ],
  reference: {
    kind: 'reference',
    source:
      'a stored long run of NUTS (4 chains, 1000 warm-up and 2500 draws each, seed 7, target acceptance 0.9: bnnReferenceRun), compared on the five function values',
  },
})

/** The targets of the `identifiability` difficulty. */
export const identifiabilityTargets: readonly ViTarget[] = [network]
