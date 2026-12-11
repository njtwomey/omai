import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { greater, matmul, type Tensor, toArray } from '../../tensor/index.ts'
import { madeMasks } from './structured.ts'

/** Which inputs reach which outputs through the masks: the sign of the product of the layers, `[d, d]`. */
function reach(masks: readonly Tensor[]): number[][] {
  let p: Tensor = masks[0] as Tensor
  for (const m of masks.slice(1)) p = matmul(p, m) as Tensor
  return toArray(greater(p, 0)) as unknown as number[][]
}

/** The autoregressive pattern: input i reaches output j only when the degree of i is below the degree of j. */
const allowed = (degrees: readonly number[]): boolean[][] => degrees.map((a) => degrees.map((b) => a < b))

describe('madeMasks', () => {
  it('gives the masks alone, natural order and cyclic degrees, when there are no options', () => {
    const masks = madeMasks(3, [4])
    expect(masks).toHaveLength(2)
    // Input degrees 1 2 3, hidden degrees 1 2 1 2: a hidden unit sees inputs of degree at most its own.
    expect(toArray(masks[0] as Tensor)).toEqual([
      [1, 1, 1, 1],
      [0, 1, 0, 1],
      [0, 0, 0, 0],
    ])
    // An output of degree k sees hidden units of degree below k.
    expect(toArray(masks[1] as Tensor)).toEqual([
      [0, 1, 1],
      [0, 0, 1],
      [0, 1, 1],
      [0, 0, 1],
    ])
  })

  it('with options returns the same masks and the degrees', () => {
    const c = madeMasks(3, [4], {})
    expect(c.inputDegrees).toEqual([1, 2, 3])
    expect(c.hiddenDegrees).toEqual([[1, 2, 1, 2]])
    expect(c.masks.map((m) => toArray(m))).toEqual(madeMasks(3, [4]).map((m) => toArray(m)))
  })

  it('every output depends only on inputs of smaller degree, for each ordering and any depth', () => {
    for (const ordering of ['natural', 'reversed', [2, 3, 1, 4], 'random'] as const) {
      const c = madeMasks(4, [12, 12], { ordering, key: key(2) })
      expect(c.inputDegrees.slice().sort()).toEqual([1, 2, 3, 4])
      // With cyclic degrees every degree 1 .. d - 1 is present in each layer, so every allowed path exists.
      expect(reach(c.masks).map((r) => r.map(Boolean))).toEqual(allowed(c.inputDegrees))
    }
  })

  it('reverses and permutes as asked', () => {
    expect(madeMasks(4, [6], { ordering: 'reversed' }).inputDegrees).toEqual([4, 3, 2, 1])
    expect(madeMasks(4, [6], { ordering: [3, 1, 4, 2] }).inputDegrees).toEqual([3, 1, 4, 2])
  })

  it('a random ordering is a permutation, deterministic in the key and different for other keys', () => {
    const draw = (s: number): number[] => madeMasks(6, [8], { ordering: 'random', key: key(s) }).inputDegrees
    expect(draw(1)).toEqual(draw(1))
    for (const s of [0, 1, 2, 3]) expect(draw(s).slice().sort()).toEqual([1, 2, 3, 4, 5, 6])
    expect(new Set([0, 1, 2, 3, 4].map((s) => draw(s).join(','))).size).toBeGreaterThan(1)
  })

  it('random degrees lie between the smallest degree of the layer below and d - 1, and never leak', () => {
    for (const s of [0, 1, 2, 3, 4, 5]) {
      const c = madeMasks(5, [10, 10, 10], { ordering: 'random', degrees: 'random', key: key(s) })
      let lowest = Math.min(...c.inputDegrees)
      for (const layer of c.hiddenDegrees) {
        expect(layer).toHaveLength(10)
        for (const m of layer) {
          expect(m).toBeGreaterThanOrEqual(lowest)
          expect(m).toBeLessThanOrEqual(4)
        }
        lowest = Math.min(...layer)
      }
      const r = reach(c.masks)
      const ok = allowed(c.inputDegrees)
      for (const [i, row] of r.entries()) for (const [j, v] of row.entries()) if (v) expect(ok[i]?.[j]).toBe(true)
    }
  })

  it('draws different random degrees for different keys, and the same for the same key', () => {
    const draw = (s: number): string =>
      madeMasks(6, [16], { degrees: 'random', key: key(s) })
        .hiddenDegrees.map((l) => l.join(','))
        .join(';')
    expect(draw(0)).toBe(draw(0))
    expect(draw(0)).not.toBe(draw(1))
  })

  it('refuses d below 2, an ordering that is not a permutation, and randomness without a key', () => {
    expect(() => madeMasks(1, [2])).toThrow(/at least two/)
    expect(() => madeMasks(3, [4], { ordering: [1, 1, 2] })).toThrow(/permutation/)
    expect(() => madeMasks(3, [4], { ordering: 'random' })).toThrow(/needs a key/)
    expect(() => madeMasks(3, [4], { degrees: 'random' })).toThrow(/needs a key/)
  })
})
