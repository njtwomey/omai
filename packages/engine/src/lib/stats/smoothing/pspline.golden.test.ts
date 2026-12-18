import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { pspline, psplineGcvPath } from './pspline.ts'

learnGolden('P-splines against numpy and scipy', 'stats/smoothing/pspline', {
  fit: ([x, y], p) => {
    const fit = pspline(x as Tensor, y as Tensor, {
      lambda: num(p, 'smoothing'),
      segments: num(p, 'segments'),
      degree: num(p, 'degree'),
      order: num(p, 'order'),
      range: [-1, 1],
    })
    return {
      coef: fit.coef,
      fitted: fit.fitted,
      leverage: fit.leverage,
      edf: [fit.edf],
      rss: [fit.rss],
      gcv: [fit.gcv],
    }
  },
  path: ([x, y, logs], p) => {
    const path = psplineGcvPath(x as Tensor, y as Tensor, logs as Tensor, {
      segments: num(p, 'segments'),
      range: [-1, 1],
    })
    return { gcv: path.gcv, edf: path.edf }
  },
  gcv: ([x, y], p) => {
    const fit = pspline(x as Tensor, y as Tensor, { lambda: 'gcv', segments: num(p, 'segments'), range: [-1, 1] })
    return { logLambda: [Math.log(fit.lambda)], gcv: [fit.gcv], edf: [fit.edf] }
  },
})
