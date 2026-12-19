import { describe, expect, it } from 'vitest'
import { esnFit, esnPredict, reservoir } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { abs, arange, max, mul, sin, sliceAxis, sub, toFlat } from '../tensor/index.ts'
import { echoStateNetwork } from './reservoir.ts'

const series = sin(mul(arange(0, 61), 0.3))
const x = sliceAxis(series, 0, 0, 60)
const y = sliceAxis(series, 0, 1, 61)
const res = reservoir({ units: 12, spectralRadius: 0.9 }, key(0))

describe('echoStateNetwork', () => {
  // A planted structure: the next value of a sine wave is a fixed function of the recent ones, which a reservoir holds.
  it('forecasts a sine wave one step ahead on steps it was not fitted on', () => {
    const longer = sin(mul(arange(0, 121), 0.3))
    const fitted = echoStateNetwork({ reservoir: res, washout: 10 }).fit({
      x: sliceAxis(longer, 0, 0, 80),
      y: sliceAxis(longer, 0, 1, 81),
    })
    // Teacher forced over the whole series, scored on the 40 steps after the training ones.
    const all = fitted.predict(sliceAxis(longer, 0, 0, 120))
    const error = max(abs(sub(sliceAxis(longer, 0, 81, 121), sliceAxis(all, 0, 80, 120))))
    expect(toFlat(error)[0]).toBeLessThan(0.01)
  })

  it('reads out what esnFit and esnPredict read, and again when revived from its parameters', () => {
    const plain = esnFit(res, x, y, { washout: 5 })
    const estimator = echoStateNetwork({ reservoir: res, washout: 5 })
    const fitted = estimator.fit({ x, y })
    const expected = toFlat(esnPredict(plain, x))
    expect(toFlat(fitted.predict(x))).toEqual(expected)
    expect(toFlat(estimator.revive(JSON.parse(JSON.stringify(fitted.params))).predict(x))).toEqual(expected)
    expect(fitted.generate(3).shape).toEqual([3, 1])
    expect(() => estimator.fit({ x })).toThrow()
  })

  it('records the states, the weights and the states of a query, when asked', () => {
    const on = echoStateNetwork({ reservoir: res, washout: 5 }).withObservables({ fit: 'all', predict: 'all' })
    const fitted = on.fit({ x, y })
    expect(fitted.observed['solver/states'].shape).toEqual([60, 12])
    expect(fitted.observed['solver/weights'].shape).toEqual([14, 1])
    expect(fitted.query(x).observed['query/states'].shape).toEqual([60, 12])
  })
})
