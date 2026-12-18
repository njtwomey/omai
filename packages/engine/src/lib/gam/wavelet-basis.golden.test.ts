import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { waveletBasis } from './wavelet-basis.ts'

learnGolden('the wavelet basis against PyWavelets', 'gam/wavelet_basis', {
  wavelet: ([x], p) => ({
    X: waveletBasis(x as Tensor, { wavelet: str(p, 'wavelet'), level: num(p, 'level'), range: [0, 1] }).X,
  }),
})
