import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { mixtureOfExpertsAlgorithm } from './experts.ts'

// The engine moves the gate by a few damped Newton steps per iteration; with sixty of them the gate reaches the optimum
// scipy finds, so every iteration is the exact EM step of the oracle's transcription.
learnGolden('EM for a mixture of linear experts against exact EM written out with numpy and scipy', 'mixture/experts', {
  moe: (inputs, p) => {
    const [x, y, gate, experts, variances] = inputs as [Tensor, Tensor, Tensor, Tensor, Tensor]
    const alg = mixtureOfExpertsAlgorithm(
      x,
      y,
      {
        start: {
          gate: toArray(gate) as number[][],
          experts: toArray(experts) as number[][],
          variances: toArray(variances) as number[],
        },
        gateSteps: 60,
        gateRidge: num(p, 'ridge'),
        tol: 0,
      },
      key(0),
    )
    const s = runAlgorithm(alg, { maxSteps: num(p, 'steps') }).state
    return {
      gate: tensor(s.gate),
      experts: tensor(s.experts),
      variances: s.variances,
      logLikelihood: s.logLikelihood,
      resp: tensor(s.resp),
    }
  },
})
