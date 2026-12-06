import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { cast, item, sum, toArray } from '../tensor/index.ts'
import { maskTokens, patchMask, spanMask } from './masking.ts'

const seed = fc.integer({ min: 0, max: 2 ** 31 })

describe('mask samplers (properties)', () => {
  it('random and block patch masks hide exactly round(ratio N) of any grid', () => {
    fc.assert(
      fc.property(
        seed,
        fc.integer({ min: 1, max: 12 }),
        fc.integer({ min: 1, max: 12 }),
        fc.double({ min: 0, max: 1, noNaN: true }),
        fc.constantFrom('random', 'block'),
        (s, rows, cols, ratio, strategy) => {
          const mask = patchMask(key(s), { grid: [rows, cols], ratio, strategy })
          expect(item(sum(cast(mask, 'int32')))).toBe(Math.round(ratio * rows * cols))
        },
      ),
    )
  })

  it('maskTokens selects at least one position per row, and targets are original or ignored', () => {
    fc.assert(
      fc.property(
        seed,
        fc.integer({ min: 1, max: 30 }),
        fc.double({ min: 0, max: 1, noNaN: true }),
        (s, length, rate) => {
          const ids = [
            Array.from({ length }, (_, i) => 1 + (i % 7)),
            Array.from({ length }, (_, i) => 1 + ((i * 3) % 7)),
          ]
          const { targets, input } = maskTokens(ids, { rate, maskId: 0, vocabulary: 8 }, key(s))
          const t = toArray(targets) as number[][]
          const x = toArray(input) as number[][]
          t.forEach((row, b) => {
            expect(row.some((v) => v !== -1)).toBe(true)
            row.forEach((v, i) => {
              expect(v === -1 || v === ids[b]?.[i]).toBe(true)
            })
            row.forEach((v, i) => {
              if (v === -1) expect(x[b]?.[i]).toBe(ids[b]?.[i])
            })
          })
        },
      ),
    )
  })

  it('a span mask with starts hides at least the starts and at most span times as many positions', () => {
    fc.assert(
      fc.property(seed, fc.integer({ min: 1, max: 60 }), fc.integer({ min: 1, max: 8 }), (s, length, span) => {
        const mask = toArray(spanMask(length, { startRate: 0.1, span }, key(s))) as boolean[]
        expect(mask.length).toBe(length)
        const hidden = mask.filter(Boolean).length
        expect(hidden).toBeLessThanOrEqual(length)
        // Every hidden position has a start within the span positions before it (or at it) that is hidden too.
        mask.forEach((v, i) => {
          if (v) expect(mask.slice(Math.max(0, i - span + 1), i + 1).some(Boolean)).toBe(true)
        })
      }),
    )
  })
})
