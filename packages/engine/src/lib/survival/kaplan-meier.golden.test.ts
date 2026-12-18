import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { kaplanMeierAlgorithm } from './kaplan-meier.ts'

const json = (values: readonly number[]): unknown => ({ dtype: 'float64', shape: [values.length], data: values })

// The algorithm takes one subject per step. After the last event of each event time the curve is the product-limit
// estimate of statsmodels' `SurvfuncRight` (the factors of tied events telescope to `1 - d / n`), with Greenwood's
// standard error; the reference's cases of `survival/estimators` are reused (time, survival, standard error, subjects at
// risk and events at each event time, in that order).
describe('kaplanMeierAlgorithm against statsmodels SurvfuncRight', () => {
  for (const c of loadFixture('survival/estimators').cases.filter((k) => k.name.startsWith('km/'))) {
    it(c.name, () => {
      const [time, event] = c.inputs.map((v) => decode(v) as Tensor) as [Tensor, Tensor]
      const reference = Array.from(toFlat(decode(c.output) as Tensor))
      const m = reference.length / 5
      const part = (k: number): number[] => reference.slice(k * m, (k + 1) * m)
      const [eventTimes, survival, standardError, atRisk, events] = [0, 1, 2, 3, 4].map(part) as [
        number[],
        number[],
        number[],
        number[],
        number[],
      ]
      const t = Array.from(toFlat(time))
      const n = t.length
      const alg = kaplanMeierAlgorithm(time, event)
      const stepped: number[] = []
      const errors: number[] = []
      const risk: number[] = []
      let eventsSoFar = 0
      for (const [k, at] of eventTimes.entries()) {
        // The subjects before this time have left the risk set; its events come first among the ones at the time.
        const before = t.filter((v) => v < (at as number)).length
        const steps = before + (events[k] as number)
        const run = runAlgorithm(alg, { maxSteps: steps })
        stepped.push(run.state.survival)
        const observed = alg.observe?.(run.state, steps)?.metrics
        errors.push(observed?.['standardError'] ?? Number.NaN)
        risk.push(n - before)
        eventsSoFar += events[k] as number
        expect(run.state.nEvents, `${c.name} events up to ${at}`).toBe(eventsSoFar)
      }
      expectMatches(tensor(stepped), json(survival), c.rtol, c.atol, `${c.name} survival`)
      // Greenwood's sum is infinite once the last subject at risk has an event: the reference has no standard error then.
      const finite = standardError.map((v) => Number.isFinite(v))
      expectMatches(
        tensor(errors.filter((_, k) => finite[k])),
        json(standardError.filter((_, k) => finite[k])),
        c.rtol,
        c.atol,
        `${c.name} standard error`,
      )
      expectMatches(tensor(risk), json(atRisk), c.rtol, c.atol, `${c.name} subjects at risk`)
      const whole = runAlgorithm(alg, { maxSteps: n })
      expect(whole.status).toBe('completed')
      expect(whole.steps).toBe(n)
      expect(whole.state.nEvents + whole.state.nCensored).toBe(n)
    })
  }
})
