// The k nearest neighbours by the matrix product of the descriptors, against a brute-force reference that sorts every distance
// (by distance, then train index): the same matches, in the same order, with the same distances to the bit, and the fall-backs.
import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../testing/arbitrary.ts'
import { key, normal, uniform } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

type Rows = number[][]

/** `n` descriptors of `d` entries, each a function of a uniform and a standard normal number. */
function rows(seed: number, n: number, d: number, f: (u: number, g: number) => number): Rows {
  const u = toFlat(uniform(key(seed), [n, d]))
  const g = toFlat(normal(key(seed + 1000), [n, d]))
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: d }, (_, j) => f(u[i * d + j] ?? 0, g[i * d + j] ?? 0)),
  )
}

/** The k nearest of every query by sorting all the distances: what `knnMatch` returns. */
function reference(q: Rows, t: Rows, k: number): V.DMatch[][] {
  return q.map((a, queryIdx) => {
    const all = t.map((b, trainIdx) => ({ queryIdx, trainIdx, distance: V.descriptorDistance(a, b, 'l2') }))
    all.sort((m1, m2) => m1.distance - m2.distance || m1.trainIdx - m2.trainIdx)
    return all.slice(0, k)
  })
}

/** The matches as text: query, train and the distance's bits. */
function listing(matches: readonly (readonly V.DMatch[])[]): string[] {
  return matches.map((ms) =>
    ms.map((m) => `${m.queryIdx}:${m.trainIdx}:${Object.is(m.distance, -0) ? '-0' : m.distance}`).join(' '),
  )
}

const KS = [1, 2, 3, 7, 20]

describe('nearest neighbours by the matrix product', () => {
  it('are the sorted distances, to the bit, on every kind of descriptor set', () => {
    const base = rows(11, 60, 24, (_u, g) => g * 100)
    const perturbed: Rows = []
    for (const scale of [0, 1e-15, 1e-12])
      for (const b of base) perturbed.push(b.map((v, j) => v * (1 + scale * ((j % 3) - 1))))
    const sets: [string, Rows, Rows][] = [
      ['uniform', rows(1, 120, 32, (u) => u), rows(2, 150, 32, (u) => u)],
      ['five dimensions', rows(3, 100, 5, (_u, g) => g), rows(4, 130, 5, (_u, g) => g)],
      ['offset by a million', rows(5, 90, 16, (u) => 1e6 + u), rows(6, 110, 16, (u) => 1e6 + u)],
      [
        'bytes of 128 entries',
        rows(7, 100, 128, (u) => Math.floor(u * 256)),
        rows(8, 120, 128, (u) => Math.floor(u * 256)),
      ],
      ['three levels (ties)', rows(9, 100, 8, (u) => Math.floor(u * 3)), rows(10, 130, 8, (u) => Math.floor(u * 3))],
      ['near duplicates', base, perturbed],
      ['exact duplicates', base, [...base, ...base, ...base]],
    ]
    for (const [name, q, t] of sets)
      for (const k of KS) expect(listing(V.knnMatch(q, t, k)), `${name}, k = ${k}`).toEqual(listing(reference(q, t, k)))
  })

  it('are the sorted distances for random sets, dimensions and neighbour counts', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 1000 }),
        fc.integer({ min: 1, max: 30 }),
        fc.integer({ min: 2, max: 40 }),
        fc.integer({ min: 1, max: 40 }),
        fc.constantFrom(1, 2, 5, 12),
        fc.constantFrom(0, 1, 4, 255),
        (seed, n, m, d, k, levels) => {
          const f = levels === 0 ? (_u: number, g: number): number => g : (u: number): number => Math.floor(u * levels)
          const q = rows(seed, n, d, f)
          const t = rows(seed + 1, m, d, f)
          expect(listing(V.knnMatch(q, t, k))).toEqual(listing(reference(q, t, Math.min(k, m))))
        },
      ),
      { numRuns: RUNS },
    )
  })

  it('take tensors and typed arrays as the direct route did', () => {
    const q = rows(21, 40, 16, (u) => Math.floor(u * 8))
    const t = rows(22, 60, 16, (u) => Math.floor(u * 8))
    const expected = listing(reference(q, t, 3))
    const tensor = (r: Rows) => fromStorage(Float64Array.from(r.flat()), [r.length, 16], 'float64')
    expect(listing(V.knnMatch(tensor(q), tensor(t), 3))).toEqual(expected)
    expect(
      listing(
        V.knnMatch(
          q.map((r) => Float32Array.from(r)),
          t.map((r) => Uint8Array.from(r)),
          3,
        ),
      ),
    ).toEqual(expected)
  })

  it('leave what is not plain to the direct route: NaN, infinities, k of 33 or more, other distances, descriptors of other lengths', () => {
    const q = rows(31, 20, 8, (_u, g) => g)
    const t = rows(32, 40, 8, (_u, g) => g)
    const withNaN = t.map((r, i) => (i % 7 === 3 ? r.map((v, j) => (j === 2 ? Number.NaN : v)) : r))
    // A NaN distance orders against nothing: the nearest ones are the sorted distances, the NaN ones last, by index.
    expect(listing(V.knnMatch(q, withNaN, 3))).toEqual(listing(reference(q, withNaN, 3)))
    const withInfinity = t.map((r, i) => (i % 5 === 0 ? r.map((v, j) => (j === 1 ? Number.POSITIVE_INFINITY : v)) : r))
    expect(listing(V.knnMatch(q, withInfinity, 2))).toEqual(listing(reference(q, withInfinity, 2)))
    expect(listing(V.knnMatch(q, t, 33))).toEqual(listing(reference(q, t, 33)))
    expect(listing(V.knnMatch(q, t, 100))).toEqual(listing(reference(q, t, 100)))
    expect(V.knnMatch(q, t, 0).every((ms) => ms.length === 0)).toBe(true)
    expect(() =>
      V.knnMatch(
        q,
        rows(33, 40, 5, (_u, g) => g),
        2,
      ),
    ).toThrow()
    const large = rows(34, 30, 8, (_u, g) => g * 1e200)
    expect(listing(V.knnMatch(large, large, 2))).toEqual(listing(reference(large, large, 2)))
  })

  it('give the matches of the ratio test and the cross-check that the sorted distances give', () => {
    const q = rows(41, 50, 32, (_u, g) => g)
    const t = rows(42, 70, 32, (_u, g) => g)
    const nearest = reference(q, t, 2)
    const ratio = nearest.flatMap(([a, b]) =>
      a !== undefined && b !== undefined && a.distance < 0.75 * b.distance ? [a] : [],
    )
    expect(listing([V.ratioTestMatch(q, t)])).toEqual(listing([ratio]))
    const forward = V.matchDescriptors(q, t)
    expect(listing([forward])).toEqual(listing([reference(q, t, 1).flat()]))
    const backward = reference(t, q, 1).flat()
    const mutual = forward.filter((m) => backward[m.trainIdx]?.trainIdx === m.queryIdx)
    expect(listing([V.matchDescriptors(q, t, { crossCheck: true })])).toEqual(listing([mutual]))
  })
})
