import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import { entropyMinimisation } from './semi-supervised.ts'

learnGolden('entropy minimisation against direct minimisation', 'learn/entropy_minimisation', {
  proba: (inputs, p) => {
    const [x, y] = inputs as [Tensor, Tensor]
    const proba = entropyMinimisation({ lambda: num(p, 'lam'), l2: num(p, 'l2') })
      .fit({ x, y })
      .predictProba(x)
    const [n = 0, k = 0] = proba.shape
    const flat = toFlat(proba)
    return { proba: Array.from({ length: n }, (_, i) => flat.slice(i * k, (i + 1) * k)) }
  },
})
