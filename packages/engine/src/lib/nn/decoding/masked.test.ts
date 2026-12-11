import { describe, expect, it } from 'vitest'
import { toFlat } from '../../tensor/index.ts'
import { type MaskFraction, maskSchedule } from './masked.ts'

describe('maskSchedule', () => {
  it('rounds up the share still masked, as MaskGIT does', () => {
    expect(Array.from(toFlat(maskSchedule('linear', 10, 5)))).toEqual([8, 6, 4, 2, 0])
    // ceil(16 cos(pi t / 8)) for t = 1..3 is 14.78, 11.31 and 6.12.
    expect(Array.from(toFlat(maskSchedule('cosine', 16, 4)))).toEqual([15, 12, 7, 0])
    // 1 - r^2 gives 7.5 for the first round, which would not fall from 8 by one.
    expect(Array.from(toFlat(maskSchedule('square', 8, 4)))).toEqual([7, 6, 4, 0])
    expect(Array.from(toFlat(maskSchedule('cube', 8, 2)))).toEqual([7, 0])
  })

  it('takes a function of the decoded share', () => {
    expect(Array.from(toFlat(maskSchedule((r) => 1 - r, 10, 5)))).toEqual([8, 6, 4, 2, 0])
  })

  it('falls by at least one each round and ends at zero, whatever the schedule, length and number of rounds', () => {
    for (const schedule of ['cosine', 'linear', 'square', 'cube'] as MaskFraction[])
      for (const n of [1, 2, 5, 17])
        for (const rounds of [1, 2, 3, 6, 20]) {
          const m = Array.from(toFlat(maskSchedule(schedule, n, rounds)))
          const all = [n, ...m]
          expect(m.at(-1), `${String(schedule)} ${n} ${rounds}`).toBe(0)
          for (let i = 1; i < all.length; i++) {
            const drop = (all[i - 1] as number) - (all[i] as number)
            expect(drop, `${String(schedule)} ${n} ${rounds} round ${i}`).toBeGreaterThanOrEqual(rounds <= n ? 1 : 0)
          }
        }
  })

  it('with more rounds than positions, reveals nothing in some rounds but never rises', () => {
    expect(Array.from(toFlat(maskSchedule('linear', 3, 6)))).toEqual([3, 2, 2, 1, 1, 0])
  })

  it('refuses a non-positive length or number of rounds', () => {
    expect(() => maskSchedule('linear', 0, 3)).toThrow(/positive/)
    expect(() => maskSchedule('linear', 3, 0)).toThrow(/positive/)
  })
})
