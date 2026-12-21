import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { kernelDensityDetector } from './density-detector.ts'

learnGolden("the kernel density detector against scipy's gaussian_kde", 'anomaly/density_detector', {
  kde: (inputs, p) => {
    const [x, q] = inputs as [Tensor, Tensor]
    const f = kernelDensityDetector({ bandwidth: num(p, 'factor') }).fit({ x })
    return { logDensity: f.logDensity(q), trainingScores: f.trainingScores }
  },
})
