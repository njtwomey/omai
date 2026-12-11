import { describe, expect, it } from 'vitest'
import { beta, foldIn, key, normal, permutation } from '../random/index.ts'
import { arange, cast, mod, oneHot, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { mixupBatch } from './mixup.ts'

const rows = (v: Value): number[][] => toArray(v) as number[][]
const flat = (v: Value): number[] => Array.from(toFlat(v))
const x = tensor([
  [0, 0],
  [1, 0],
  [0, 2],
  [3, 1],
  [-1, 4],
])
const labels = tensor([0, 1, 2, 1, 0], { dtype: 'int32' })

describe('mixupBatch', () => {
  it('mixes each row with its partner by lambda x + (1 - lambda) x_partner, with the documented draws', () => {
    const out = mixupBatch(key(1), x, labels, 3, 0.4)
    const lambda = flat(beta(foldIn(key(1), 0), [5], 0.4, 0.4))
    const partner = flat(permutation(foldIn(key(1), 1), 5))
    expect(flat(out.lambda)).toEqual(lambda)
    expect(flat(out.partner)).toEqual(partner)
    for (const [i, row] of rows(out.x).entries())
      for (const [j, v] of row.entries())
        expect(v).toBeCloseTo(
          (lambda[i] as number) * (rows(x)[i]?.[j] as number) +
            (1 - (lambda[i] as number)) * (rows(x)[partner[i] as number]?.[j] as number),
          14,
        )
  })

  it('mixes the targets with the same weights: rows sum to 1 and equal lambda e_y + (1 - lambda) e_(y of partner)', () => {
    const out = mixupBatch(key(2), x, labels, 3, 1)
    expect(out.y.shape).toEqual([5, 3])
    const hot = rows(oneHot(labels, 3))
    const [lambda, partner] = [flat(out.lambda), flat(out.partner)]
    for (const [i, row] of rows(out.y).entries()) {
      expect(row.reduce((acc, v) => acc + v, 0)).toBeCloseTo(1, 14)
      for (const [k, v] of row.entries())
        expect(v).toBeCloseTo(
          (lambda[i] as number) * (hot[i]?.[k] as number) +
            (1 - (lambda[i] as number)) * (hot[partner[i] as number]?.[k] as number),
          14,
        )
    }
  })

  it('draws the partners as a permutation and puts each mixed point on the segment between a pair', () => {
    const out = mixupBatch(key(3), x, labels, 3, 1)
    expect([...flat(out.partner)].sort((p, q) => p - q)).toEqual([0, 1, 2, 3, 4])
    const [lambda, partner] = [flat(out.lambda), flat(out.partner)]
    for (const [i, row] of rows(out.x).entries()) {
      const [own, other] = [rows(x)[i] as number[], rows(x)[partner[i] as number] as number[]]
      // On the segment: (mixed - own) is (1 - lambda) times (other - own).
      for (const [j, v] of row.entries())
        expect(v - (own[j] as number)).toBeCloseTo(
          (1 - (lambda[i] as number)) * ((other[j] as number) - (own[j] as number)),
          14,
        )
    }
  })

  it('has a mean weight of 1/2 at alpha = 1, nearly 1/2 everywhere at a large alpha, and mostly 0 or 1 at a small one', () => {
    const n = 500
    const many = normal(key(9), [n, 2])
    const parity = cast(mod(arange(0, n), 2), 'int32')
    const mean = (v: number[]): number => v.reduce((acc, w) => acc + w, 0) / v.length
    expect(mean(flat(mixupBatch(key(4), many, parity, 2, 1).lambda))).toBeCloseTo(0.5, 1)
    const even = flat(mixupBatch(key(4), many, parity, 2, 1e4).lambda)
    expect(Math.max(...even.map((v) => Math.abs(v - 0.5)))).toBeLessThan(0.05)
    const sharp = flat(mixupBatch(key(4), many, parity, 2, 0.01).lambda)
    expect(sharp.filter((v) => v < 0.05 || v > 0.95).length / n).toBeGreaterThan(0.85)
  })

  it('mixes any batch whose first axis is the example, and soft targets already mixed', () => {
    const images = normal(key(5), [4, 2, 3])
    const out = mixupBatch(key(6), images, tensor([0, 1, 1, 0], { dtype: 'int32' }), 2, 1)
    expect(out.x.shape).toEqual([4, 2, 3])
    const [lambda, partner] = [flat(out.lambda), flat(out.partner)]
    const mixed = toArray(out.x) as number[][][]
    const original = toArray(images) as number[][][]
    for (let i = 0; i < 4; i++)
      for (let r = 0; r < 2; r++)
        for (let c = 0; c < 3; c++)
          expect(mixed[i]?.[r]?.[c]).toBeCloseTo(
            (lambda[i] as number) * (original[i]?.[r]?.[c] as number) +
              (1 - (lambda[i] as number)) * (original[partner[i] as number]?.[r]?.[c] as number),
            14,
          )
    const again = mixupBatch(key(7), images, out.y, 2, 1)
    for (const row of rows(again.y)) expect(row.reduce((acc, v) => acc + v, 0)).toBeCloseTo(1, 14)
  })

  it('refuses a non-positive alpha or class count and targets that do not match the rows', () => {
    expect(() => mixupBatch(key(0), x, labels, 3, 0)).toThrow(/alpha/)
    expect(() => mixupBatch(key(0), x, labels, 3, -1)).toThrow(/alpha/)
    expect(() => mixupBatch(key(0), x, labels, 0, 1)).toThrow(/classes/)
    expect(() => mixupBatch(key(0), x, tensor([0, 1], { dtype: 'int32' }), 3, 1)).toThrow(/y must be/)
    expect(() =>
      mixupBatch(
        key(0),
        x,
        tensor([
          [0, 1],
          [1, 0],
          [0, 1],
          [1, 0],
          [0, 1],
        ]),
        3,
        1,
      ),
    ).toThrow(/y must be/)
  })
})
