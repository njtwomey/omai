import { learnGolden, num } from '../../testing/learn.ts'
import { gittinsIndex } from './gittins.ts'

learnGolden('the Gittins index against numpy and scipy', 'rl/gittins', {
  index: (_inputs, p) => ({
    index: [
      gittinsIndex(num(p, 'a'), num(p, 'b'), { discount: num(p, 'discount'), horizon: num(p, 'horizon'), tol: 1e-8 }),
    ],
  }),
})
