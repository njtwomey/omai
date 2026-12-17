import { describe, expect, it } from 'vitest'
import { accuracyScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, floor, greater, mod, mul, stack, toFlat } from '../tensor/index.ts'
import { bagData, meanMapClassifier, meanOperator } from './weak-supervision.ts'

// Ten bags of forty rows, bag b holding about (b + 1) / 11 of class 1, three units from class 0 in the first feature.
const B = 10
const size = 40
const i = arange(B * size)
const bag = floor(mul(i, 1 / size))
const label = greater(mul(add(bag, 1), size / 11), mod(i, size))
const x = add(stack([mul(label, 3), mul(label, 0)], 1), normal(key(5), [B * size, 2]))
const proportions = Array.from({ length: B }, (_, b) => {
  const one = toFlat(label)
    .slice(b * size, (b + 1) * size)
    .reduce((s, v) => s + Number(v), 0)
  return [1 - one / size, one / size]
})
const data = bagData(x, toFlat(bag), { proportions })

const accuracy = (predicted: unknown): number =>
  accuracyScore(toFlat(label).map(Number), toFlat(predicted as never)).estimate.value

describe('mean map', () => {
  it('finds the class means from the bags and classifies with them', () => {
    const fitted = meanMapClassifier().fit(data)
    expect(fitted.params.classMeans[0]?.[0]).toBeCloseTo(0, 0)
    expect(fitted.params.classMeans[1]?.[0]).toBeCloseTo(3, 0)
    expect(accuracy(fitted.predict(x))).toBeGreaterThan(0.9)
  })

  it('smooths one mean per bag and class over the graph of bags', () => {
    const fitted = meanMapClassifier({ gamma: 1, graph: 'proportion' }).fit(data)
    expect(accuracy(fitted.predict(x))).toBeGreaterThan(0.8)
  })

  it('records the estimate once and the weights at every step', () => {
    const fitted = meanMapClassifier()
      .withObservables({ fit: { 'solver/classMeans': true, 'solver/weights': true, 'solver/loss': true } })
      .fit(data)
    expect(fitted.observed['solver/classMeans'].values).toHaveLength(1)
    expect(fitted.observed['solver/classMeans'].values[0]?.shape).toEqual([2, 3])
    const steps = fitted.observed['solver/weights'].values
    expect(steps.length).toBeGreaterThan(2)
    expect(steps.at(-1)?.shape).toEqual([3, 2])
  })

  it('refuses bags that all have the same proportions', () => {
    const same = proportions.map(() => [0.5, 0.5])
    expect(() => meanOperator(x, toFlat(bag), same)).toThrow(/do not tell/)
  })
})
