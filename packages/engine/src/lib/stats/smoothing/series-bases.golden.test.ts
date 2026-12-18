import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { fourierBasis } from './series-bases.ts'

learnGolden('the Fourier basis against numpy', 'stats/smoothing/series_bases', {
  fourier: ([x], p) => {
    const basis = fourierBasis(x as Tensor, { period: num(p, 'period'), harmonics: num(p, 'harmonics') })
    return { X: basis.X, penalty: basis.penalties[0] as Tensor }
  },
})
