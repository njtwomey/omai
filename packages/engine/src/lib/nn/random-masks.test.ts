import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { full, tensor, toFlat } from '../tensor/index.ts'
import { randomMasks } from './pruning.ts'

const params = { a: full([10, 10], 1), b: full([4, 5], 2), bias: tensor([1, 2, 3]) }
const zeros = (m: unknown): number => toFlat(m as never).filter((v) => v === 0).length

describe('randomMasks', () => {
  it('removes the fraction of each weight layer and leaves biases', () => {
    const m = randomMasks(params, 0.3, key(3))
    expect([zeros(m['a']), zeros(m['b']), zeros(m['bias'])]).toEqual([30, 6, 0])
  })

  it('removes the fraction of the whole network when global', () => {
    const m = randomMasks(params, 0.5, key(3), { scope: 'global' })
    expect(zeros(m['a']) + zeros(m['b'])).toBe(60)
  })

  it('keeps what an earlier mask removed, and depends only on the key', () => {
    const first = randomMasks(params, 0.2, key(4))
    const second = randomMasks(params, 0.5, key(5), { masks: first })
    const before = toFlat(first['a'] as never)
    toFlat(second['a'] as never).forEach((v, i) => {
      if (before[i] === 0) expect(v).toBe(0)
    })
    expect(toFlat(randomMasks(params, 0.2, key(4))['a'] as never)).toEqual(before)
  })
})
