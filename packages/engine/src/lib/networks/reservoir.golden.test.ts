import { learnGolden, num } from '../../testing/learn.ts'
import type { Reservoir } from '../nn/index.ts'
import { asTensor, type Tensor } from '../tensor/index.ts'
import { echoStateNetwork } from './reservoir.ts'

learnGolden(
  "the echo state network's readout against scikit-learn Ridge on the reservoir's states",
  'networks/reservoir',
  {
    readout: ([u, y, held, w, win], p) => {
      const res: Reservoir = {
        units: (w as Tensor).shape[0] ?? 0,
        inputSize: ((win as Tensor).shape[1] ?? 1) - 1,
        leak: num(p, 'leak'),
        inputScale: num(p, 'scale'),
        bias: num(p, 'bias'),
        w: asTensor(w as Tensor) as Tensor,
        win: asTensor(win as Tensor) as Tensor,
      }
      const f = echoStateNetwork({ reservoir: res, washout: num(p, 'washout'), ridge: num(p, 'ridge') }).fit({
        x: u as Tensor,
        y: y as Tensor,
      })
      return { weights: f.params.weights, predict: f.predict(held as Tensor) }
    },
  },
)
