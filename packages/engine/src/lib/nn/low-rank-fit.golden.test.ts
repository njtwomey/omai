import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { type LowRankFitOptions, lowRankFit } from './low-rank-fit.ts'

learnGolden('Low-rank fits against torch SGD and Adam, and numpy singular values', 'nn/low_rank_fit', {
  lowRankFit: ([target, a, b], p) => {
    const fit = lowRankFit(target as Tensor, {
      rank: num(p, 'rank'),
      scale: p['scale'] as NonNullable<LowRankFitOptions['scale']>,
      alpha: num(p, 'alpha'),
      optimiser: p['optimiser'] as NonNullable<LowRankFitOptions['optimiser']>,
      learningRate: num(p, 'learningRate'),
      steps: num(p, 'steps'),
      init: p['init'] === 'pissa' ? 'pissa' : { a: a as Tensor, b: b as Tensor },
      every: 1000,
    })
    return {
      losses: fit.losses,
      spectrum: fit.checkpoints[fit.checkpoints.length - 1]?.spectrum as Tensor,
      floor: [fit.floor],
      scale: [fit.scale],
      targetSpectrum: fit.targetSpectrum,
    }
  },
})
