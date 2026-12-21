import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { changePointDetector } from './series-detectors.ts'

// The same fixture as the BOCPD detector of timeseries: Adams and MacKay's recursion in numpy and scipy, run on the series in
// the detector's own unit (centred on the median, divided by the noise of the successive differences).
learnGolden(
  'the change-point detector against Adams and MacKay in numpy and scipy',
  'timeseries/bocpd_detector',
  {
    detector: ([y], p) => {
      const fitted = changePointDetector({
        shift: str(p, 'shift') as 'mean' | 'mean-and-variance',
        hazard: num(p, 'hazard'),
        delay: num(p, 'delay'),
      }).fit({ x: y as Tensor })
      return {
        scores: fitted.anomalyScores(y as Tensor),
        centre: fitted.params.model.centre,
        noise: fitted.params.model.noise,
      }
    },
  },
  ['detector'],
)
