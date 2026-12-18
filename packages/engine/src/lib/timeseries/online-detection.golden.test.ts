import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  type Alarm,
  type CusumOptions,
  cusumAlgorithm,
  type PageHinkleyOptions,
  pageHinkleyAlgorithm,
} from './online-detection.ts'

// CUSUM and Page-Hinkley have no library reference: the cases are the published recursions written out in numpy. Each
// row of a case is a step: the two statistics after it (and after any reset), its alarm flag and the alarm's direction.
const direction = (a: Alarm | undefined): number => (a === undefined ? 0 : a.direction === 'up' ? 1 : -1)

describe('the change detectors against recursions written out in numpy', () => {
  for (const c of loadFixture('timeseries/online_detection').cases) {
    it(c.name, () => {
      const x = toFlat(decode(c.inputs[0]) as Tensor)
      const p = c.params
      const rowsOf: number[][] = []
      for (let k = 1; k <= x.length; k++) {
        if (c.fn === 'cusum') {
          const options: CusumOptions = {
            allowance: p['allowance'] as number,
            threshold: p['threshold'] as number,
            warmup: p['warmup'] as number,
            resetOnAlarm: p['reset'] as boolean,
            ...(p['target'] === undefined ? {} : { target: p['target'] as number, sigma: p['sigma'] as number }),
          }
          const s = runAlgorithm(cusumAlgorithm(x, options), { maxSteps: k }).state
          const last = s.alarms.at(-1)
          const fired = last?.index === k - 1
          rowsOf.push([s.high, s.low, fired ? 1 : 0, fired ? direction(last) : 0])
        } else {
          const options: PageHinkleyOptions = {
            delta: p['delta'] as number,
            threshold: p['threshold'] as number,
            alpha: p['alpha'] as number,
            minInstances: p['minInstances'] as number,
            direction: p['direction'] as 'up' | 'down' | 'both',
            resetOnAlarm: p['reset'] as boolean,
          }
          const s = runAlgorithm(pageHinkleyAlgorithm(x, options), { maxSteps: k }).state
          const last = s.alarms.at(-1)
          const fired = last?.index === k - 1
          rowsOf.push([s.up - s.upMin, s.down - s.downMin, fired ? 1 : 0, fired ? direction(last) : 0])
        }
      }
      const got = fromStorage(Float64Array.from(rowsOf.flat()), [x.length, 4], 'float64')
      expectMatches(got, c.output, c.rtol, c.atol, c.name)
      // The reference has alarms to find: a case without any would check nothing about them.
      expect(rowsOf.some((r) => r[2] === 1)).toBe(true)
    })
  }
})
