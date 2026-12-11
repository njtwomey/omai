import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal, uniform } from '../../random/index.ts'
import {
  arange,
  expandDims,
  greater,
  greaterEqual,
  matmul,
  max,
  mul,
  reshape,
  sliceAxis,
  sum,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { maskedSoftmax } from './attention.ts'
import {
  type OnlineSoftmaxState,
  onlineSoftmaxInit,
  onlineSoftmaxMerge,
  onlineSoftmaxOutput,
} from './online-softmax.ts'

const close = (a: Value, b: Value, tol = 1e-12): void => {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  for (let i = 0; i < x.length; i++) expect(Math.abs((x[i] as number) - (y[i] as number))).toBeLessThan(tol)
}

/** Fold the keys in blocks of the given sizes, in the given order of blocks. */
function blocked(
  scores: Value,
  values: Value,
  sizes: readonly number[],
  order: readonly number[],
  mask?: Value,
): OnlineSoftmaxState {
  const starts = sizes.map((_, i) => sizes.slice(0, i).reduce((a, b) => a + b, 0))
  let state = onlineSoftmaxInit(scores.shape[0] as number, values.shape[1] as number)
  for (const b of order) {
    const lo = starts[b] as number
    const hi = lo + (sizes[b] as number)
    state = onlineSoftmaxMerge(
      state,
      sliceAxis(scores, 1, lo, hi),
      sliceAxis(values, 0, lo, hi),
      mask === undefined ? undefined : sliceAxis(mask, 1, lo, hi),
    )
  }
  return state
}

const scores = normal(key(1), [3, 10])
const values = normal(key(2), [10, 2])
const everything = greater(zeros([3, 10]), -1)
/** Softmax attention over all the keys at once, as the library computes it. */
const direct = (z: Value, v: Value, mask?: Value): Value =>
  matmul(maskedSoftmax(z, mask ?? greater(zeros(z.shape), -1)), v)

describe('online softmax', () => {
  it('equals softmax attention however the keys are split and in whatever order the blocks come', () => {
    const want = direct(scores, values, everything)
    const splits: number[][] = [[10], [5, 5], [3, 3, 4], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [7, 3], [2, 6, 2]]
    for (const sizes of splits) {
      const forward = sizes.map((_, i) => i)
      close(onlineSoftmaxOutput(blocked(scores, values, sizes, forward)), want)
      close(onlineSoftmaxOutput(blocked(scores, values, sizes, [...forward].reverse())), want)
    }
  })

  it('ends with the row maximum and the sum of exp(score - maximum) over all the keys', () => {
    const state = blocked(scores, values, [4, 6], [1, 0])
    const rowMax = max(scores, -1)
    expect(toFlat(state.max)).toEqual(toFlat(rowMax))
    const z = toFlat(scores)
    const m = toFlat(rowMax)
    const expected = m.map((top, r) => z.slice(r * 10, r * 10 + 10).reduce((a, x) => a + Math.exp(x - top), 0))
    toFlat(state.normaliser).forEach((l, r) => {
      expect(Math.abs(l - (expected[r] as number))).toBeLessThan(1e-12)
    })
  })

  it('takes a mask, treats minus infinity scores the same way, and keeps the state of a query that sees nothing in a block', () => {
    const allowed = greater(uniform(key(3), [3, 10]), 0.5)
    const infinite = where(allowed, scores, Number.NEGATIVE_INFINITY)
    const want = direct(scores, values, allowed)
    close(onlineSoftmaxOutput(blocked(scores, values, [3, 3, 4], [0, 1, 2], allowed)), want)
    close(onlineSoftmaxOutput(blocked(infinite, values, [3, 3, 4], [2, 0, 1])), want)
    // One query that can see only the keys of the last block: the first two blocks leave its state empty.
    const one = sliceAxis(scores, 0, 0, 1)
    const late = greaterEqual(expandDims(arange(10), 0), 6)
    close(onlineSoftmaxOutput(blocked(one, values, [3, 3, 4], [0, 1, 2], late)), direct(one, values, late))
    const afterTwo = blocked(one, values, [3, 3, 4], [0, 1], late)
    expect(toFlat(afterTwo.max)).toEqual([Number.NEGATIVE_INFINITY])
    expect(toFlat(afterTwo.normaliser)).toEqual([0])
  })

  it('gives a zero output to a query that sees no key, as maskedSoftmax does', () => {
    const one = sliceAxis(scores, 0, 0, 1)
    const nothing = greater(zeros([1, 10]), 1)
    const state = blocked(one, values, [5, 5], [0, 1], nothing)
    expect(toFlat(state.max)).toEqual([Number.NEGATIVE_INFINITY])
    expect(toFlat(onlineSoftmaxOutput(state))).toEqual([0, 0])
    close(onlineSoftmaxOutput(state), direct(one, values, nothing))
  })

  it('does not overflow on scores in the hundreds', () => {
    const big = mul(scores, 300)
    const out = onlineSoftmaxOutput(blocked(big, values, [2, 4, 4], [0, 1, 2]))
    expect(toFlat(out).every(Number.isFinite)).toBe(true)
    close(out, direct(big, values, everything))
  })

  it('has finite gradients through masked scores, equal to those of the direct route', () => {
    const allowed = greater(uniform(key(4), [3, 10]), 0.4)
    const weight = normal(key(5), [3, 2])
    const viaBlocks = (p: { z: Value; v: Value }): Value =>
      sum(mul(onlineSoftmaxOutput(blocked(p.z, p.v, [3, 3, 4], [0, 1, 2], allowed)), weight))
    const viaDirect = (p: { z: Value; v: Value }): Value => sum(mul(direct(p.z, p.v, allowed), weight))
    const a = grad(viaBlocks)({ z: scores, v: values })
    const b = grad(viaDirect)({ z: scores, v: values })
    for (const name of ['z', 'v'] as const) {
      const x = toFlat(a[name])
      const y = toFlat(b[name])
      expect(x.every(Number.isFinite)).toBe(true)
      for (let i = 0; i < x.length; i++) expect(Math.abs((x[i] as number) - (y[i] as number))).toBeLessThan(1e-10)
    }
  })

  it('carries leading batch dimensions', () => {
    const z = normal(key(6), [2, 3, 8])
    const v = normal(key(7), [2, 8, 2])
    let state = onlineSoftmaxInit(3, 2, [2])
    for (const [lo, hi] of [
      [0, 5],
      [5, 8],
    ] as const)
      state = onlineSoftmaxMerge(state, sliceAxis(z, 2, lo, hi), sliceAxis(v, 1, lo, hi))
    expect(state.accumulator.shape).toEqual([2, 3, 2])
    const out = onlineSoftmaxOutput(state)
    for (let b = 0; b < 2; b++) {
      const zb = reshape(sliceAxis(z, 0, b, b + 1), [3, 8])
      const vb = reshape(sliceAxis(v, 0, b, b + 1), [8, 2])
      close(reshape(sliceAxis(out, 0, b, b + 1), [3, 2]), direct(zb, vb))
    }
    expect(toFlat(onlineSoftmaxOutput(onlineSoftmaxInit(2, 1)))).toEqual([0, 0])
    expect(tensor([1]).shape).toEqual([1])
  })
})
