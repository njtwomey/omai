import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { num, str } from '../../testing/learn.ts'
import { type Tensor, tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type BetaLoss, miniBatchNmfAlgorithm } from './minibatch-nmf.ts'

// The algorithm itself on the MiniBatchNMF fixture of scikit-learn from fixed initial factors: the components H after
// the last step and the number of steps taken (the fixture's weights and transform come from the estimator's last pass).
describe('miniBatchNmfAlgorithm against scikit-learn MiniBatchNMF', () => {
  for (const c of loadFixture('decomposition/minibatch_nmf').cases) {
    it(c.name, () => {
      const [x, w0, h0] = c.inputs.map((t) => decode(t) as Tensor)
      const p = c.params as Record<string, unknown>
      const betaLoss: BetaLoss =
        typeof p['betaLoss'] === 'string' ? (str(p, 'betaLoss') as BetaLoss) : num(p, 'betaLoss')
      const noImprovement = num(p, 'maxNoImprovement')
      const rows = (x as Tensor).shape[0] ?? 1
      const batch = Math.min(Math.max(1, num(p, 'batchSize')), rows)
      const state = runAlgorithm(
        miniBatchNmfAlgorithm(
          toArray(x as Tensor) as number[][],
          toArray(w0 as Tensor) as number[][],
          toArray(h0 as Tensor) as number[][],
          {
            betaLoss,
            batchSize: num(p, 'batchSize'),
            tol: num(p, 'tol'),
            maxNoImprovement: noImprovement < 0 ? null : noImprovement,
            maxIterations: num(p, 'maxIter'),
            alphaW: num(p, 'alphaW'),
            alphaH: num(p, 'alphaH'),
            l1Ratio: num(p, 'l1Ratio'),
            forgetFactor: num(p, 'forgetFactor'),
            freshRestarts: p['freshRestarts'] === true,
            freshRestartsMaxIter: num(p, 'freshRestartsMaxIter'),
          },
        ),
        { maxSteps: num(p, 'maxIter') * Math.ceil(rows / batch) },
      ).state
      const out = c.output as Record<string, unknown>
      expectMatches(tensor(state.h), out['components'], c.rtol, c.atol, `${c.name} components`)
      expectMatches(state.step, out['nSteps'], 0, 0, `${c.name} steps`)
    })
  }
})
