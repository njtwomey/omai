import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { tensor } from '../../tensor/index.ts'
import { bayesianSignedRankTest } from './bayesian.ts'

learnGolden('the Bayesian signed-rank test against its sampling in numpy', 'stats/tests/signed_rank', {
  signed: ([d], p) => {
    const r = bayesianSignedRankTest(d as Tensor, { rope: num(p, 'rope'), prior: num(p, 'prior'), samples: 40000 })
    return { shares: tensor([r.left, r.rope, r.right]) }
  },
})
