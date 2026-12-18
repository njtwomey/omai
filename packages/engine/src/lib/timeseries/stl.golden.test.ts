import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type StlOptions, stlAlgorithm } from './stl.ts'

// The STL cases of the seasonal decomposition fixture, run as a stepped algorithm: trend, seasonal, remainder and the
// robustness weights of statsmodels' STL.
describe('STL as an algorithm against statsmodels', () => {
  for (const c of loadFixture('timeseries/decomposition').cases.filter((x) => x.fn === 'stl')) {
    it(c.name, () => {
      const y = toFlat(decode(c.inputs[0]) as Tensor)
      const { algorithm, steps } = stlAlgorithm(y, c.params['options'] as StlOptions)
      const s = runAlgorithm(algorithm, { maxSteps: steps }).state
      expect(s.t).toBe(steps)
      const resid = Array.from(y, (v, i) => v - (s.season[i] ?? 0) - (s.trend[i] ?? 0))
      const rows = [Array.from(s.trend), Array.from(s.season), resid, Array.from(s.weights)]
      expectMatches(
        fromStorage(Float64Array.from(rows.flat()), [4, y.length], 'float64'),
        c.output,
        c.rtol,
        c.atol,
        c.name,
      )
    })
  }
})
