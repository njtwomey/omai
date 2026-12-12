import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { toArray } from '../../tensor/index.ts'
import { runAlgorithm } from '../../trace/index.ts'
import { hartCondensing, hartCondensingAlgorithm } from './hart-condensing.ts'
import { condensedNearestNeighbour } from './undersampling.ts'

const line = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 0, 1, 1, 1] }

// Two Gaussian classes whose means are separated by shift, 60 points each.
const blobs = (shift: number, seed: number): { x: number[][]; y: number[] } => {
  const points = toArray(normal(key(seed), [120, 2])) as number[][]
  return {
    x: points.map(([a, b], i) => [(a as number) + (i < 60 ? 0 : shift), b as number]),
    y: points.map((_, i) => (i < 60 ? 0 : 1)),
  }
}

/** Nearest-neighbour classification by the store, written out: squared distances, ties to the earlier stored row. */
function wrongByStore(x: number[][], y: number[], store: readonly number[]): number {
  let wrong = 0
  x.forEach((row, i) => {
    let best = -1
    let bestDistance = Number.POSITIVE_INFINITY
    for (const s of store) {
      const d = row.reduce((a, v, j) => a + (v - ((x[s] as number[])[j] as number)) ** 2, 0)
      if (d < bestDistance) {
        bestDistance = d
        best = s
      }
    }
    if (y[best] !== y[i]) wrong++
  })
  return wrong
}

describe('hartCondensing walk', () => {
  it('follows the rule step by step on a line: seed row 0, add row 3 in the first pass, row 2 in the second', () => {
    const r = hartCondensing(line)
    expect(r.store).toEqual([0, 3, 2])
    expect(r.passes).toBe(3)
    expect(r.consistent).toBe(true)
    expect(r.steps).toHaveLength(18)
    expect(r.steps.filter((s) => s.added)).toEqual([
      { row: 0, added: true, pass: 1 },
      { row: 3, added: true, pass: 1 },
      { row: 2, added: true, pass: 2 },
    ])
    // A stored row is passed over, not examined again: row 0 is a step of every pass and never added after the first.
    expect(r.steps.filter((s) => s.row === 0).map((s) => s.added)).toEqual([true, false, false])
  })

  it('has a different scan order give a different store, and a reversed line seeds with the last row', () => {
    const reversed = hartCondensing(line, { order: [5, 4, 3, 2, 1, 0] })
    expect(reversed.store).toEqual([5, 2, 3])
    expect(reversed.passes).toBe(3)
    expect(reversed.consistent).toBe(true)
  })

  it('stops at the pass limit without claiming consistency', () => {
    const r = hartCondensing(line, { maxPasses: 1 })
    expect(r.store).toEqual([0, 3])
    expect(r.passes).toBe(1)
    expect(r.consistent).toBe(false)
    expect(wrongByStore(line.x, line.y, r.store)).toBe(1)
  })
})

describe('hartCondensing on overlapping classes', () => {
  const data = blobs(1.5, 5)

  it('keeps a store that classifies every training row correctly, whatever the scan order, and is smaller than the data', () => {
    for (const order of [{}, { key: key(1) }, { key: key(2) }]) {
      const r = hartCondensing(data, order)
      expect(r.consistent).toBe(true)
      expect(wrongByStore(data.x, data.y, r.store)).toBe(0)
      expect(r.store.length).toBeLessThan(120)
      expect(new Set(r.store).size).toBe(r.store.length)
    }
  })

  it('keeps far fewer rows when the classes are well apart', () => {
    const apart = blobs(6, 7)
    const r = hartCondensing(apart)
    expect(r.consistent).toBe(true)
    expect(r.store.length).toBeLessThan(10)
    expect(wrongByStore(apart.x, apart.y, r.store)).toBe(0)
  })

  it('repeats exactly for the same key', () => {
    const a = hartCondensing(data, { key: key(3) })
    const b = hartCondensing(data, { key: key(3) })
    expect(a).toEqual(b)
  })

  it('differs from the one-sided rule of the under-samplers, which keeps all of the minority and misses rows', () => {
    const whole = hartCondensing(data).store
    const oneSided = condensedNearestNeighbour({ samplingStrategy: 'all' }).fitResample(data, { key: key(0) })
    const kept = Array.from(oneSided.indices)
    // Hart's store is consistent; the one-sided store, built class against class, is not.
    expect(wrongByStore(data.x, data.y, whole)).toBe(0)
    expect(wrongByStore(data.x, data.y, kept)).toBeGreaterThan(0)
  })

  it('ends with several neighbours too, without re-examining stored rows', () => {
    const r = hartCondensing(data, { nNeighbors: 3 })
    expect(r.passes).toBeGreaterThan(0)
    expect(new Set(r.store).size).toBe(r.store.length)
    // A stored row is passed over: it is added once and never again.
    expect(r.steps.filter((s) => s.added).length).toBe(r.store.length)
  })
})

describe('hartCondensingAlgorithm', () => {
  it('examines one row a step, with the store size never falling and the metrics on the tape', () => {
    const algorithm = hartCondensingAlgorithm(line)
    const first = runAlgorithm(algorithm, { maxSteps: 1 })
    expect(first.state.steps).toHaveLength(1)
    expect(first.state.store).toEqual([0])
    const seen = algorithm.observe?.(runAlgorithm(algorithm, { maxSteps: 4 }).state, 4)
    expect(seen?.metrics).toEqual({ storeSize: 2, row: 3, added: 1, pass: 1 })
  })

  it('refuses a bad order, bad counts and data without labels', () => {
    expect(() => hartCondensing(line, { order: [0, 1, 2] })).toThrow(/permutation/)
    expect(() => hartCondensing(line, { order: [0, 0, 1, 2, 3, 4] })).toThrow(/permutation/)
    expect(() => hartCondensing(line, { nNeighbors: 0 })).toThrow(/nNeighbors/)
    expect(() => hartCondensing(line, { maxPasses: 0 })).toThrow(/maxPasses/)
    expect(() => hartCondensing({ x: line.x })).toThrow()
  })
})

describe('the walk without revisits', () => {
  it('is the full walk with the steps on stored rows left out', () => {
    const data = { x: toArray(normal(key(4), [60, 2])) as number[][], y: Array.from({ length: 60 }, (_, i) => i % 2) }
    const full = hartCondensing(data)
    const short = hartCondensing(data, { recordRevisits: false })
    expect(short.store).toEqual(full.store)
    expect(short.passes).toBe(full.passes)
    expect(short.consistent).toBe(full.consistent)
    const stored = new Set<number>()
    const outside = full.steps.filter(({ row, added }) => {
      const skip = stored.has(row)
      if (added) stored.add(row)
      return !skip
    })
    expect(short.steps).toEqual(outside)
    expect(short.steps.length).toBeLessThan(full.steps.length)
  })
})
