import { normal } from 'omai-engine/dists'
import { ksgMutualInformation } from 'omai-engine/information'
import { key, split } from 'omai-engine/random'
import { add, linspace, log1p, mul, neg, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Information theory',
  lede: 'Entropy, divergence and mutual information, and the codes built on them.',
  body: [
    '`omai-engine/information` measures information: entropy, cross-entropy, KL and Jensen-Shannon divergences and mutual information for tables, closed forms for distributions, and estimators from samples (plug-in, Kozachenko-Leonenko, KSG, transfer entropy). It also has the codes of the textbooks: Huffman and arithmetic coding, Lempel-Ziv, Hamming, Reed-Solomon and convolutional codes with Viterbi decoding, and channel capacity by Blahut-Arimoto.',
    'Below, the mutual information of a pair of correlated normals is estimated from 500 samples with the KSG nearest-neighbour estimator, for correlations from 0 to 0.95, and compared with the exact value -½ log(1 - ρ²).',
  ],
  reading: [
    'The estimates follow the exact curve closely. Mutual information grows slowly at small correlations and without bound as the correlation goes to 1, where one variable fixes the other.',
  ],
  api: ['information'],
  examples: ['information/lz77'],
  next: [
    'Use 100 samples instead of 500 and see the estimates scatter.',
    'Make y = x² + noise: the correlation is near zero, but the mutual information is not.',
    'Compress a string with `huffmanCode` and compare its length with the entropy.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const rho = linspace(0, 0.95, 12)
  const keys = split(key(11), 12)
  // Draw x and y with correlation r, then estimate their mutual information.
  const estimateAt = (r: number, i: number) => {
    const [kx, kz] = split(keys[i] ?? key(0), 2)
    const x = normal(0, 1).sample(kx ?? key(0), [500])
    const z = normal(0, 1).sample(kz ?? key(0), [500])
    const y = add(mul(x, r), mul(z, Math.sqrt(1 - r * r)))
    return ksgMutualInformation(x, y)
  }
  const estimates = toFlat(rho).map(estimateAt)
  // The exact value: -0.5 log(1 - r²).
  const exact = mul(neg(log1p(neg(mul(rho, rho)))), 0.5)
  const curves = [
    { x: rho, y: exact, name: 'exact' },
    { x: rho, y: estimates, name: 'KSG estimate from 500 samples', markers: true },
  ]
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'correlation ρ' },
    y: { label: 'mutual information (nats)' },
  })
}
// endregion
