import { learnGolden } from '../../testing/learn.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { hastieTibshiraniCoupling, pairwiseCoupling } from './coupling.ts'

const rows = (t: Tensor) => toArray(t) as number[][]

learnGolden('coupling against numpy and scipy', 'learn/coupling', {
  exact: (inputs) => ({ p: pairwiseCoupling(rows((inputs as [Tensor])[0]), { exact: true }) }),
  bradleyTerry: (inputs) => {
    const [r, n] = inputs as [Tensor, Tensor]
    return { p: hastieTibshiraniCoupling(rows(r), { counts: rows(n) }) }
  },
})
