import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { decTarget, studentTAssignments } from './deep.ts'

learnGolden('the assignments and targets of deep embedded clustering against numpy', 'cluster/deep_clustering', {
  assignments: ([z, centres], p) => ({
    q: studentTAssignments(z as Tensor, centres as Tensor, { alpha: num(p, 'alpha') }),
  }),
  target: ([q], p) => ({ p: decTarget(q as Tensor, { power: num(p, 'power'), balance: p['balance'] === true }) }),
})
