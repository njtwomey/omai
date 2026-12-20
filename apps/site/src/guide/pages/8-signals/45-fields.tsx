import { fitField, neuralField } from 'omai-engine/fields'
import { adam } from 'omai-engine/optim'
import { key } from 'omai-engine/random'
import { add, linspace, mul, reshape, sign, sin } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Fields',
  lede: 'A signal stored as a network: give it a coordinate, it gives the value there.',
  body: [
    'A neural field is a small network fitted to map coordinates to values: a 1-D signal, an image, a signed distance to a shape, or the density and colour of a 3-D scene. `omai-engine/fields` builds them from an encoding slot (none, positional, Fourier features, a hash grid) and a backbone slot (an MLP or SIREN), fits them (`fitField`), and goes on to radiance fields (NeRF, fitted to posed images through differentiable volume rendering) and 3-D Gaussian splatting.',
    'A plain MLP on raw coordinates learns smooth functions first and fine detail very slowly (spectral bias). Below, two fields of the same size are fitted for 400 steps to a square wave with a ripple on it: one on the raw coordinate, one with a frequency encoding of six octaves.',
  ],
  reading: [
    'The field on the raw coordinate is made of a few straight pieces (its ReLU units) that cut across the jumps and miss the ripple. The encoded field follows both, lying on the signal: the encoding hands the network sines of the coordinate at several frequencies, from which sharp detail is easy to build.',
  ],
  api: ['fields', 'nn'],
  examples: ['fields/image'],
  next: [
    "Try `{ kind: 'siren' }` as the backbone on the raw coordinate.",
    'Fit an image from the `fieldImage` dataset (`inputDim: 2, outputDim: 3`).',
    'Lower the octaves to 2 and see how much detail is lost.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const x = reshape(linspace(-1, 1, 200), [200, 1])
  // A square wave with a ripple on it.
  const square = sign(sin(mul(x, 3 * Math.PI)))
  const y = add(square, mul(sin(mul(x, 20)), 0.3))
  const encodings = {
    'raw coordinate': { kind: 'none' },
    'frequency encoding': { kind: 'frequency', octaves: 6 },
  }
  const fits = Object.entries(encodings).map(([name, encoding]) => {
    const shape = { inputDim: 1, outputDim: 1, width: 32, depth: 2 }
    const field = neuralField({ ...shape, encoding, key: key(0) })
    fitField(field, { x, y }, { optimizer: adam({ learningRate: 0.01 }), steps: 400 })
    return { x, y: field.forward(x), name }
  })
  const target = { x, y, name: 'signal', colour: 'muted', dash: 'dashed' as const }
  const curves = lines([target, ...fits], { mode })
  return cartesian([curves], { mode, x: { label: 'x' }, y: { label: 'value' } })
}
// endregion
