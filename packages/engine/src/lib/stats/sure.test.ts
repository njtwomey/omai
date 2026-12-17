import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import {
  abs,
  add,
  greater,
  item,
  maximum,
  mul,
  sign,
  sub,
  sum,
  type Tensor,
  tensor,
  toFlat,
  where,
} from '../tensor/index.ts'
import { sure, sureSoftThreshold } from './normal-means.ts'

const theta = tensor([0, 0, 0, 0, 0, 0, 4, -3, 0.5, 0])
const soft = (y: Tensor, lambda: number): Tensor => mul(sign(y), maximum(sub(abs(y), lambda), 0)) as Tensor
const squared = (a: Tensor, b: Tensor): number => item(sum(mul(sub(a, b), sub(a, b))))

describe('SURE', () => {
  it('has the expected squared error for its expectation', () => {
    const lambda = 1.2
    let estimated = 0
    let lost = 0
    const draws = 3000
    for (let i = 0; i < draws; i++) {
      const y = add(theta, mul(normal(key(i), [10]), 0.7)) as Tensor
      const fit = soft(y, lambda)
      const kept = item(sum(where(greater(abs(y), lambda), 1, 0)))
      estimated += sure(y, fit, kept, 0.49)
      lost += squared(fit, theta)
      expect(toFlat(sureSoftThreshold(y, 0.7, [lambda]).risk)[0]).toBeCloseTo(sure(y, fit, kept, 0.49), 10)
    }
    expect(Math.abs(estimated - lost) / draws).toBeLessThan(0.15)
  })

  it('has its least value at one of the observations', () => {
    const y = add(theta, mul(normal(key(7), [10]), 1)) as Tensor
    const best = sureSoftThreshold(y)
    const fine = sureSoftThreshold(
      y,
      1,
      Array.from({ length: 2000 }, (_, i) => i / 400),
    )
    expect(Math.min(...(toFlat(best.risk) as number[]))).toBeLessThanOrEqual(
      Math.min(...(toFlat(fine.risk) as number[])) + 1e-9,
    )
    expect(toFlat(best.mean)).toEqual(toFlat(soft(y, best.lambda)))
  })
})
