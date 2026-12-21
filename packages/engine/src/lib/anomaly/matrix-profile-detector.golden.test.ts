import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { matrixProfileDetector } from './series-detectors.ts'

learnGolden('the matrix profile detector against stumpy', 'anomaly/matrix_profile_detector', {
  profile: ([x], p) => {
    const f = matrixProfileDetector({ window: num(p, 'window'), normalize: p['normalize'] === true }).fit({
      x: x as Tensor,
    })
    return { profile: f.params.model.profile, scores: f.anomalyScores(x as Tensor) }
  },
})
