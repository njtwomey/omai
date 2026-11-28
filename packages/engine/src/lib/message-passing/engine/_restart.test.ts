import { describe, expect, it } from 'vitest'
import { allFinite, carryFinite, largestOf, recordLargest } from './_restart.ts'

describe('the largest residual', () => {
  it('is a loop: a million of them do not overflow the call stack, and a NaN is a NaN', () => {
    const many = new Float64Array(1_000_000)
    many[777_777] = 3
    expect(largestOf(many, 0)).toBe(3)
    expect(largestOf([], 0)).toBe(0)
    expect(largestOf([-2, -1])).toBe(-1)
    expect(largestOf([1, Number.NaN, 2], 0)).toBeNaN()
  })

  it('recorded by the residual schedule, it is what a scan of the same values gives, for every floor', () => {
    const arrays = [[0.5, 2, 2, 1], [0, -0], [-0, 0], [3, Number.NaN, 1], [Number.NaN], [-1, -2], [], [0, 0.25]]
    for (const values of arrays) {
      // The first of the largest values that are not NaN, as the queue of the residual schedule has it on top.
      const finite = values.filter((v) => !Number.isNaN(v))
      const top = finite.reduce<number | undefined>((m, v) => (m === undefined || v > m ? v : m), undefined)
      const recorded = values.slice()
      recordLargest(recorded, top, finite.length < values.length)
      for (const floor of [undefined, 0, -1, 1, 2])
        expect(Object.is(largestOf(recorded, floor), largestOf(values, floor)), `${values} floor ${floor}`).toBe(true)
    }
  })
})

describe('whether the messages are finite', () => {
  it('-Infinity is allowed, NaN and +Infinity are not', () => {
    expect(allFinite([[1, Number.NEGATIVE_INFINITY]])).toBe(true)
    expect(
      allFinite([
        [1, 2],
        [Number.NaN, 0],
      ]),
    ).toBe(false)
    expect(allFinite([[Number.POSITIVE_INFINITY, 0]])).toBe(false)
  })

  it('a step from known finite messages that writes finite ones makes messages known to be finite, without a scan', () => {
    const before: (readonly number[])[] = [
      [1, 2],
      [3, 4],
    ]
    expect(allFinite(before)).toBe(true)
    const next = before.slice()
    next[1] = [5, 6]
    carryFinite(before, next, [1])
    // Known, so not scanned again: a write behind the engine's back (never done to the messages of a state) goes unseen.
    next[0] = [Number.NaN, 0]
    expect(allFinite(next)).toBe(true)
  })

  it('nothing is carried from messages not known to be finite, or past a message that is not', () => {
    const before: (readonly number[])[] = [
      [1, 2],
      [3, 4],
    ]
    expect(allFinite(before)).toBe(true)
    const poisoned = before.slice()
    poisoned[0] = [Number.NaN, 1]
    carryFinite(before, poisoned, [0])
    expect(allFinite(poisoned)).toBe(false)
    const unknown: (readonly number[])[] = [
      [Number.POSITIVE_INFINITY, 0],
      [1, 1],
    ]
    const after = unknown.slice()
    after[1] = [2, 2]
    carryFinite(unknown, after, [1])
    expect(allFinite(after)).toBe(false)
  })
})
