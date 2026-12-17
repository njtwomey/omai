import { learnGolden, num } from '../../testing/learn.ts'
import { type TensorLike, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { gaussianKde } from './density.ts'
import { kdeBandwidthAlgorithm } from './kde-bandwidth.ts'

learnGolden('leave-one-out kernel densities and bandwidths against scipy', 'stats/kde_leave_one_out', {
  densities: ([x], p) => ({
    log: Array.from(toFlat(gaussianKde(x as TensorLike, { bandwidth: num(p, 'factor') }).logpdfLeaveOneOut())),
  }),
  factor: ([x]) => ({
    factor: [runAlgorithm(kdeBandwidthAlgorithm(x as TensorLike), { maxSteps: 100 }).state.factor],
  }),
})
