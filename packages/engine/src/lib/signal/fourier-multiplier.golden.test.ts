import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { applyFourierMultiplier, fitFourierMultiplier } from './fourier-multiplier.ts'

learnGolden('The Fourier multiplier against numpy', 'signal/fourier_multiplier', {
  fit: ([inputs, outputs], p) => {
    const fit = fitFourierMultiplier(
      inputs as Tensor,
      outputs as Tensor,
      p['ridge'] === undefined ? {} : { ridge: num(p, 'ridge') },
    )
    return { re: fit.re, im: fit.im }
  },
  apply: ([re, im, x]) => ({ values: applyFourierMultiplier({ re: re as Tensor, im: im as Tensor }, x as Tensor) }),
})
