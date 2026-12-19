import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor } from '../tensor/index.ts'
import { enetPath } from './paths.ts'

describe('elastic-net paths against scikit-learn enet_path', () => {
  for (const c of loadFixture('linear/paths').cases) {
    for (const precompute of [true, false]) {
      it(`${c.name} (${precompute ? 'Gram' : 'residual'} form)`, () => {
        const [x, y] = c.inputs.map((v) => decode(v) as Tensor) as [Tensor, Tensor]
        const path = enetPath(
          { x, y },
          {
            l1Ratio: c.params['l1Ratio'] as number,
            alphas: c.params['alphas'] as number[],
            fitIntercept: false,
            tol: 1e-12,
            maxIterations: 100_000,
            precompute,
          },
        )
        expectMatches(tensor(path.coefs as number[][]), c.output, c.rtol, c.atol, c.name)
      })
    }
  }
})
