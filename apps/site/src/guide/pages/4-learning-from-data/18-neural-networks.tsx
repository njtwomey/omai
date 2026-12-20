import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { mlpClassifier } from 'omai-engine/networks'
import { key } from 'omai-engine/random'
import { take } from 'omai-engine/tensor'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { classField, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Neural networks',
  lede: 'Layers, losses and optimisers in `nn`; networks trained as estimators in `networks`.',
  body: [
    '`omai-engine/nn` is the toolkit: layers (`linear`, convolutions, attention, normalisation), containers (`mlp`, `Sequential`), losses, initialisers and the training loop, all on the tensor library and its gradients. `omai-engine/networks` turns networks into estimators: `mlpClassifier`, `mlpRegressor`, autoencoders, graph networks, image classifiers and more, each with `fit`, `predict` and a session that steps the training one epoch at a time.',
    "`mlpClassifier` follows scikit-learn's MLPClassifier: the hidden widths, the activation, an optimiser over minibatches (`adam`, `sgd`) or L-BFGS over all rows, and an L2 penalty.",
    'Below, a network with two hidden layers of sixteen units is trained for 150 epochs on the two-moons rows.',
  ],
  reading: [
    "The boundary is a smooth curve that follows the two moons, which no linear model can draw. Where there are no rows the network's probability goes to 0 or 1 with no evidence for it; a Gaussian process or a Bayesian network would stay unsure there.",
  ],
  api: ['nn', 'networks'],
  examples: ['networks/classification', 'networks/few-labels'],
  next: [
    'Use one hidden layer of two units: what boundary can it draw?',
    "Change `activation` to `'tanh'` and `solver` to `'lbfgs'`.",
    'Open a session and draw `train/loss` per epoch.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 200, noise: 0.2 }, key: key(0) })
  // Two hidden layers of sixteen units, Adam over minibatches, 150 epochs.
  const network = mlpClassifier({ hidden: [16, 16], epochs: 150 })
  const fitted = network.fit(data, { key: key(1) })
  // The network's probability of class 1 over a grid.
  const plane = planeOver(data.x)
  const proba = take(fitted.predictProba?.(plane.grid) ?? [], [1], 1)
  const label = `P(class 1), accuracy ${fitted.score?.(data).toFixed(2)}`
  return classField({ plane, values: proba, labels: data.y, mode, label })
}
// endregion
