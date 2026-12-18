import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type GarchParameters, type GarchSpec, garchFilterAlgorithm } from './volatility.ts'

// The GARCH recursion of the arch package written out in numpy (arch is not installed): per step the conditional
// variance, the standardised residual and the log-likelihood so far, for GARCH, GJR-GARCH and ARCH structures with
// Gaussian and Student-t innovations.
describe('the GARCH filter against the arch recursion in numpy', () => {
  for (const c of loadFixture('timeseries/volatility').cases) {
    it(c.name, () => {
      const y = toFlat(decode(c.inputs[0]) as Tensor)
      const p = c.params
      const spec: GarchSpec = {
        p: p['p'] as number,
        o: p['o'] as number,
        q: p['q'] as number,
        mean: p['mean'] as 'constant' | 'zero',
        ...(p['distribution'] === 't' ? { distribution: 't' as const } : {}),
      }
      const params: GarchParameters = {
        mu: p['mu'] as number,
        omega: p['omega'] as number,
        alpha: p['alpha'] as number[],
        gamma: p['gamma'] as number[],
        beta: p['beta'] as number[],
        ...(p['nu'] === undefined ? {} : { nu: p['nu'] as number }),
      }
      const algorithm = garchFilterAlgorithm(y, spec, params)
      const rowsOf: number[][] = []
      // One run per prefix: the state after k observations is the filter's row for the k-th.
      for (let k = 1; k <= y.length; k++) {
        const s = runAlgorithm(algorithm, { maxSteps: k }).state
        rowsOf.push([s.variance, s.residual / Math.sqrt(s.variance), s.logLikelihood])
      }
      expectMatches(
        fromStorage(Float64Array.from(rowsOf.flat()), [y.length, 3], 'float64'),
        c.output,
        c.rtol,
        c.atol,
        c.name,
      )
    })
  }
})
