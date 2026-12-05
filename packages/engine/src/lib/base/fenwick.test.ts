import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { fenwick } from './fenwick.ts'

/** The definitions, by passes over a plain array: the reference for every operation. */
const naivePrefix = (values: readonly number[], count: number): number =>
  values.slice(0, count).reduce((a, b) => a + b, 0)

const naiveFind = (values: readonly number[], target: number): number => {
  let best = 0
  for (let count = 0; count <= values.length; count++) if (naivePrefix(values, count) <= target) best = count
  return best
}

describe('fenwick', () => {
  it('adds, sums prefixes and finds a running total, as the passes over a plain array do', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 70 }),
        fc.array(fc.tuple(fc.nat(1000), fc.integer({ min: 0, max: 9 })), { maxLength: 120 }),
        fc.array(fc.integer({ min: -2, max: 400 }), { minLength: 1, maxLength: 12 }),
        (size, updates, targets) => {
          const start = Array.from({ length: size }, (_, i) => (i * 7) % 3)
          const tree = fenwick(size, start)
          const values = [...start]
          for (const [at, delta] of updates) {
            tree.add(at % size, delta)
            values[at % size] = (values[at % size] as number) + delta
          }
          for (let count = 0; count <= size; count++) expect(tree.prefix(count)).toBe(naivePrefix(values, count))
          for (let i = 0; i < size; i++) expect(tree.get(i)).toBe(values[i])
          expect(tree.total()).toBe(naivePrefix(values, size))
          for (const target of targets) expect(tree.find(target)).toBe(naiveFind(values, target))
        },
      ),
    )
  })

  it('finds the last of the positions that share a running total (zero values are skipped)', () => {
    const tree = fenwick(5, [2, 0, 0, 3, 0])
    // The prefixes for counts 0 to 5 are 0, 2, 2, 2, 5, 5: the largest count with prefix <= 2 is 3, and <= 4 is also 3.
    expect(tree.find(2)).toBe(3)
    expect(tree.find(4)).toBe(3)
    expect(tree.find(5)).toBe(5)
    expect(tree.find(1)).toBe(0)
    expect(tree.find(0)).toBe(0)
  })

  it('treats a target that is NaN, negative or beyond the total as the cumulative-frequency lookup needs', () => {
    const tree = fenwick(4, [1, 1, 1, 1])
    expect(tree.find(Number.NaN)).toBe(0)
    expect(tree.find(-1)).toBe(0)
    expect(tree.find(4)).toBe(4)
    expect(tree.find(1e9)).toBe(4)
    expect(tree.find(Number.POSITIVE_INFINITY)).toBe(4)
  })

  it('resets to new values in one pass and starts empty without values', () => {
    const tree = fenwick(6)
    expect(tree.total()).toBe(0)
    expect(tree.find(0)).toBe(6)
    tree.add(1, 4)
    tree.reset([1, 2, 3, 4, 5, 6])
    expect(tree.prefix(6)).toBe(21)
    expect(tree.prefix(3)).toBe(6)
    expect(tree.get(5)).toBe(6)
    expect(tree.total()).toBe(21)
  })

  it('maps every value and rebuilds the tree', () => {
    const tree = fenwick(5, [5, 4, 3, 2, 1])
    tree.map((v, i) => Math.max(1, v >> 1) + i)
    // The values are now 2, 3, 3, 4, 5.
    expect([0, 1, 2, 3, 4].map((i) => tree.get(i))).toEqual([2, 3, 3, 4, 5])
    expect(tree.total()).toBe(17)
    expect(tree.prefix(3)).toBe(8)
    expect(tree.find(7)).toBe(2)
  })

  it('has no positions at size 0 and one at size 1', () => {
    const none = fenwick(0)
    expect([none.size, none.total(), none.prefix(0), none.find(3)]).toEqual([0, 0, 0, 0])
    const one = fenwick(1, [5])
    one.add(0, 2)
    expect([one.get(0), one.prefix(1), one.find(6), one.find(7)]).toEqual([7, 7, 0, 1])
  })
})
