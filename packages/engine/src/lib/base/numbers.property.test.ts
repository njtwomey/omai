import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { argsortOf, quantileOf, quantilesOf, selectInPlace } from './numbers.ts'

/** Numbers from a small pool, so that ties are common, with the signed zeros and the infinities. */
const pool = fc.array(
  fc.constantFrom(-2, -1, -0, 0, 0.5, 1, 1, 3, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY),
  {
    maxLength: 120,
  },
)
const reals = fc.array(fc.double({ noNaN: true, noDefaultInfinity: true }), { maxLength: 200 })

describe('argsortOf', () => {
  it('is the stable order: sorted values, and equal values in the order they came', () => {
    fc.assert(
      fc.property(pool, (xs) => {
        const order = argsortOf(xs)
        expect([...order].sort((a, b) => a - b)).toEqual(xs.map((_, i) => i))
        for (let k = 1; k < order.length; k++) {
          const a = xs[order[k - 1] as number] as number
          const b = xs[order[k] as number] as number
          expect(a <= b).toBe(true)
          if (a === b) expect((order[k - 1] as number) < (order[k] as number)).toBe(true)
        }
      }),
    )
  })
  it('puts NaN last, in order, after the sorted numbers', () => {
    fc.assert(
      fc.property(fc.array(fc.oneof(fc.double({ noNaN: true }), fc.constant(Number.NaN)), { maxLength: 80 }), (xs) => {
        const order = Array.from(argsortOf(xs))
        const nans = xs.flatMap((v, i) => (Number.isNaN(v) ? [i] : []))
        expect(order.slice(order.length - nans.length)).toEqual(nans)
        const numbers = order.slice(0, order.length - nans.length).map((i) => xs[i] as number)
        expect(numbers).toEqual([...numbers].sort((a, b) => a - b))
      }),
    )
  })
})

describe('selectInPlace', () => {
  it('leaves at every asked position the entry that Float64Array.sort leaves there', () => {
    fc.assert(
      fc.property(pool, fc.array(fc.nat(), { maxLength: 12 }), (xs, raw) => {
        if (xs.length === 0) return
        const sorted = Float64Array.from(xs).sort()
        const positions = raw.map((r) => r % xs.length)
        const copy = Float64Array.from(xs)
        selectInPlace(copy, positions)
        for (const p of positions) expect(Object.is(copy[p], sorted[p])).toBe(true)
        expect(Float64Array.from(copy).sort()).toEqual(sorted)
      }),
    )
  })
})

describe('quantileOf and quantilesOf', () => {
  it('equal the sorted-input quantiles bit for bit', () => {
    fc.assert(
      fc.property(
        reals,
        fc.array(fc.double({ min: 0, max: 1, noNaN: true }), { minLength: 1, maxLength: 6 }),
        (xs, qs) => {
          if (xs.length === 0) return
          const sorted = Float64Array.from(xs).sort()
          const expected = quantilesOf(sorted, qs, { sorted: true })
          expect(quantilesOf(xs, qs)).toEqual(expected)
          expect(qs.map((q) => quantileOf(xs, q))).toEqual(expected)
        },
      ),
    )
  })
})
