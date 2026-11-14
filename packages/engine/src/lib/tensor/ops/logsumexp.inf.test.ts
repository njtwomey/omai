import { describe, expect, it } from 'vitest'
import { grad, hessian, jacfwd, jvp, vmap } from '../../autodiff/index.ts'
import { logsumexp, sum, tensor, toFlat, type Value } from '../index.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
const inf = Number.POSITIVE_INFINITY

describe('logsumexp with an infinite entry', () => {
  it('the review reproduction: the gradient at [+inf, 0] is the softmax limit [1, 0]', () => {
    expect(flat(grad((x: Value) => logsumexp(x))(tensor([inf, 0])))).toEqual([1, 0])
    expect(flat(logsumexp(tensor([inf, 0])))).toEqual([inf])
  })

  it('shares the gradient between several +inf entries', () => {
    expect(flat(grad((x: Value) => logsumexp(x))(tensor([inf, 3, inf, -inf])))).toEqual([0.5, 0, 0.5, 0])
  })

  it('leaves a -inf entry exact and an all -inf row as it was (a NaN gradient)', () => {
    expect(flat(grad((x: Value) => logsumexp(x))(tensor([-inf, 0])))).toEqual([0, 1])
    expect(flat(grad((x: Value) => logsumexp(x))(tensor([-inf, -inf]))).every(Number.isNaN)).toBe(true)
  })

  it('treats each lane of an axis reduction on its own, with and without keepDims', () => {
    const x = tensor([
      [inf, 0],
      [0, 0],
    ])
    const g = flat(grad((v: Value) => sum(logsumexp(v, 1)))(x))
    expect(g.slice(0, 2)).toEqual([1, 0])
    expect(g[2]).toBeCloseTo(0.5, 14)
    expect(g[3]).toBeCloseTo(0.5, 14)
    expect(flat(logsumexp(x, 1, true))[0]).toBe(inf)
    expect(logsumexp(x, 1, true).shape).toEqual([2, 1])
    expect(flat(grad((v: Value) => sum(logsumexp(v, 1, true)))(x))).toEqual(g)
    // along the other axis: column 0 is [inf, 0], column 1 is [0, 0]
    expect(flat(grad((v: Value) => sum(logsumexp(v, 0)))(x))).toEqual([1, 0.5, 0, 0.5])
  })

  it('has a zero Hessian where the gradient is locally constant, and a forward derivative', () => {
    const x = tensor([inf, 0])
    expect(flat(hessian((v: Value) => logsumexp(v))(x))).toEqual([0, 0, 0, 0])
    expect(flat(jacfwd((v: Value) => logsumexp(v))(x))).toEqual([1, 0])
    expect(flat(jvp((v: Value) => logsumexp(v), x, tensor([2, 5])).tangent)).toEqual([2])
  })

  it('is unchanged for finite input', () => {
    const x = tensor([0.5, -2, 3.25, 1e3])
    const g = flat(grad((v: Value) => logsumexp(v))(x))
    expect(g.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14)
    const m = tensor([
      [1, 2],
      [3, 4],
    ])
    expect(flat(vmap((v: Value) => logsumexp(v))(m))).toEqual(flat(logsumexp(m, 1)))
  })
})
