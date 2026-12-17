import { describe, expect, it } from 'vitest'
import { esnFit, esnPredict, reservoir } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { arange, mul, sin, sliceAxis, toFlat } from '../tensor/index.ts'
import { echoStateNetwork } from './reservoir.ts'

const series = sin(mul(arange(0, 61), 0.3))
const x = sliceAxis(series, 0, 0, 60)
const y = sliceAxis(series, 0, 1, 61)
const res = reservoir({ units: 12, spectralRadius: 0.9 }, key(0))

describe('echoStateNetwork', () => {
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
