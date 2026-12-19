import { describe, expect, it } from 'vitest'
import { bagData } from '../learn/index.ts'
import { accuracyScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, arange, div, floor, greater, mod, mul, round, stack, sub, toArray, toFlat } from '../tensor/index.ts'
import { invCal } from './inv-cal.ts'

// Ten bags of forty rows, bag b holding (b + 1) / 11 of class 1, which lies two units from class 0 in each feature.
const B = 10
const size = 40
const i = arange(B * size)
const bag = floor(mul(i, 1 / size))
const label = greater(mul(add(bag, 1), size / 11), mod(i, size))
const x = add(stack([mul(label, 2), mul(label, 2)], 1), normal(key(3), [B * size, 2]))
// Deliberately a little off the true shares of the rows, as reported proportions are.
const share = div(round(div(mul(add(arange(B), 1), size), 11)), size)
const proportions = toArray(stack([sub(1, share), share], 1)) as number[][]
const data = bagData(x, toFlat(bag), { proportions, y: label })

describe('inverse calibration', () => {
  it('classifies rows from the proportions of bags alone', () => {
    const fitted = invCal({ kernel: 'linear' }).fit(bagData(x, toFlat(bag), { proportions }))
    expect(accuracyScore(toFlat(label), toFlat(fitted.predict(x))).estimate.value).toBeGreaterThan(0.85)
    expect(fitted.params.bagCoef).toHaveLength(B)
    const p = fitted.predictProba([
      [-1, -1],
      [3, 3],
    ])
    expect(toFlat(p)[1]).toBeLessThan(0.3)
    expect(toFlat(p)[3]).toBeGreaterThan(0.7)
  })

  it('gives each bag a tube that is wider where its proportion is extreme', () => {
    const { tubes } = invCal().fit(data).params
    expect(tubes[0] as number).toBeGreaterThan(tubes[4] as number)
    expect(tubes[4]).toBeCloseTo(0.05 / ((18 / 40) * (22 / 40)), 10)
  })

  it('records the solver at every pair it moves', () => {
    const fitted = invCal()
      .withObservables({ fit: { 'solver/dual': true, 'solver/gap': true, 'smo/alphaChanged': true } })
      .fit(data)
    const dual = toFlat(fitted.observed['solver/dual'].values)
    expect(dual.every((v, t) => t === 0 || v >= (dual[t - 1] as number) - 1e-9)).toBe(true)
    expect(toFlat(fitted.observed['solver/gap'].values).at(-1)).toBeLessThan(0.05)
    expect(fitted.score(data)).toBeGreaterThan(0.8)
  })

  it('needs two proportions per bag', () => {
    expect(() =>
      invCal().fit(bagData(x, toFlat(bag), { proportions: proportions.map(() => [0.2, 0.3, 0.5]) })),
    ).toThrow(/binary/)
    expect(() => invCal().fit({ x, y: label })).toThrow(/bagData/)
  })
})
