import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { crossEntropy } from '../../losses/index.ts'
import { adam } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, mul, reshape, sliceAxis, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import { recorder } from '../../trace/index.ts'
import { LayerNorm } from '../module/normalisation.ts'
import { activationLogger } from '../training/callbacks.ts'
import { fit } from '../training/fit.ts'
import { SpatialGatingUnit } from './gmlp.ts'
import { gMlp } from './image-networks.ts'

const close = (a: Tensor, b: Tensor, digits: number): void => {
  const want = toFlat(b)
  for (const [i, v] of toFlat(a).entries()) expect(v).toBeCloseTo(want[i] ?? 0, digits)
}

describe('SpatialGatingUnit', () => {
  const x = normal(key(1), [2, 3, 6])

  it('starts by passing the first half of the channels through', () => {
    const unit = new SpatialGatingUnit(6, 3, { key: key(0) })
    close(unit.forward(x) as Tensor, sliceAxis(x, 2, 0, 3) as Tensor, 2)
  })

  it('gates the first half by the normalised second half, mixed across the positions', () => {
    // A map that takes each position's gate from the position before it (the first from the last), with no bias.
    const unit = new SpatialGatingUnit(6, 3, { key: key(0) }).loadStateDict({
      'norm.weight': tensor([1, 1, 1]),
      'norm.bias': tensor([0, 0, 0]),
      'proj.weight': tensor([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
      ]),
      'proj.bias': tensor([0, 0, 0]),
    })
    const gate = new LayerNorm(3).forward(sliceAxis(x, 2, 3, 6)) as Tensor
    const rows = (from: number, to: number): Tensor => sliceAxis(gate, 1, from, to) as Tensor
    const u = sliceAxis(x, 2, 0, 3) as Tensor
    const position = (t: number, source: number): Tensor =>
      mul(sliceAxis(u, 1, t, t + 1), rows(source, source + 1)) as Tensor
    const out = unit.forward(x) as Tensor
    close(sliceAxis(out, 1, 0, 1) as Tensor, position(0, 2), 12)
    close(sliceAxis(out, 1, 1, 2) as Tensor, position(1, 0), 12)
    close(sliceAxis(out, 1, 2, 3) as Tensor, position(2, 1), 12)
  })

  it('has its layers logged by name during a fit, with nothing written for them', () => {
    const net = gMlp({ image: { channels: 1, height: 4, width: 4 }, classes: 2, patchSize: 2, depth: 1, key: key(2) })
    const labels = tensor([0, 1, 0, 1, 0, 1, 0, 1], { dtype: 'int32' })
    const images = add(reshape(labels, [8, 1, 1, 1]), mul(normal(key(3), [8, 1, 4, 4]), 0.1)) as Tensor
    const tape = recorder()
    fit(net, xy(images, labels), {
      tracer: tape,
      loss: (p, t) => crossEntropy(p, t),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 3,
      batchSize: 8,
      key: key(4),
      callbacks: [activationLogger({ norms: true })],
    })
    const norms = tape.events.filter((e) => e.type === 'metric' && e.name === 'activation_norm/block1.sgu.output')
    expect(norms.length).toBeGreaterThan(0)
  })
})
