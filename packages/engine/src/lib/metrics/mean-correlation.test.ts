import { describe, expect, it } from 'vitest'
import { key, normal, permutation } from '../random/index.ts'
import { concat, mul, type Tensor, take, toFlat } from '../tensor/index.ts'
import { meanCorrelationCoefficient } from './correlation-agreement.ts'

describe('meanCorrelationCoefficient', () => {
  const truth = normal(key(0), [500, 3]) as Tensor

  it('is 1 under any order, sign and scale of the columns, and says which went where', () => {
    const order = permutation(key(1), 3)
    const shuffled = mul(take(truth, order, 1), -2.5) as Tensor
    const found = meanCorrelationCoefficient(shuffled, truth)
    expect(found.value).toBeCloseTo(1, 12)
    const back = toFlat(order) as number[]
    for (const [source, column] of (toFlat(found.match) as number[]).entries()) expect(back[column]).toBe(source)
  })

  it('is near 0 for unrelated variables and ignores extra columns', () => {
    const other = normal(key(2), [500, 3]) as Tensor
    expect(meanCorrelationCoefficient(other, truth).value).toBeLessThan(0.15)
    expect(meanCorrelationCoefficient(concat([other, truth], 1), truth).value).toBeCloseTo(1, 12)
    expect(() => meanCorrelationCoefficient(truth, concat([truth, truth], 1))).toThrow(/k' >= k/)
  })
})
