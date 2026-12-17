import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { dequantise, quantise, quantParams } from './quantise.ts'

learnGolden('a clipping range against torch fake quantisation', 'nn/quantise_range', {
  range: ([x], p) => {
    const qp = quantParams(x as Tensor, {
      bits: num(p, 'bits'),
      range: num(p, 'c'),
      restricted: p['restricted'] as boolean,
    })
    return { values: dequantise(quantise(x as Tensor, qp), qp), codes: tensor([qp.qmin, qp.qmax]) }
  },
})
