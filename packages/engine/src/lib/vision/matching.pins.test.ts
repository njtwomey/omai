// Descriptor matching, pinned bit for bit: every query sorted all the train descriptors, as objects, to take the nearest few; it now keeps the
// nearest few as it scans (the same order: by distance, then by train index). The pins were taken from the code before the change.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  'knn/l2': 'cda81d81be8f6323',
  'knn/l1': 'fdf37a3db4eac4df',
  'knn/hamming': '468d8c6d11e6c585',
  'knn/forms': 'e16a361078440f0e',
  match: 'fbb0905753f467ab',
  'knn/nan': '4a50f092a68efed4',
}

const unset: string[] = []

/** Compare the hash of a group of results with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pins(name: string, group: (add: (label: string, ...xs: Value[]) => void) => void): void {
  const parts: string[] = []
  group((label, ...xs) => parts.push(`${label} ${bitsPin(xs)}`))
  const actual = hashOf(parts.join('\n'))
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, `${name}\n${parts.join('\n')}`).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

describe('descriptor matching keeps its results', () => {
  const rows = (seed: number, n: number, d: number, levels: number): number[][] => {
    const u = toFlat(uniform(key(seed), [n, d]))
    return Array.from({ length: n }, (_, i) =>
      Array.from({ length: d }, (_, j) => Math.floor((u[i * d + j] ?? 0) * levels)),
    )
  }
  const Q = rows(1, 40, 16, 4)
  const T = [...rows(2, 55, 16, 4), ...rows(1, 5, 16, 4)]
  const bytes = rows(3, 30, 8, 256)
  const train = rows(4, 36, 8, 256)

  it('the nearest neighbours under each distance, with many ties', () => {
    for (const norm of ['l2', 'l1', 'hamming'] as const)
      pins(`knn/${norm}`, (add) => {
        const q = norm === 'hamming' ? bytes : Q
        const t = norm === 'hamming' ? train : T
        for (const k of [1, 2, 3, 5, 100]) add(`k${k}`, tensorOf(V.knnMatch(q, t, k, norm)))
      })
  })

  it('tensors, typed arrays and nested arrays', () => {
    pins('knn/forms', (add) => {
      add(
        'tensor',
        tensorOf(
          V.knnMatch(
            fromStorage(Float64Array.from(Q.flat()), [40, 16], 'float64'),
            fromStorage(Float64Array.from(T.flat()), [60, 16], 'float64'),
            2,
          ),
        ),
      )
      add(
        'typed',
        tensorOf(
          V.knnMatch(
            Q.map((r) => Float32Array.from(r)),
            T.map((r) => Uint8Array.from(r)),
            2,
          ),
        ),
      )
      add('empty-train', tensorOf(V.knnMatch(Q, [], 3)))
      add('empty-query', tensorOf(V.knnMatch([], T, 3)))
      add('k0', tensorOf(V.knnMatch(Q, T, 0)))
    })
  })

  it('matching, the cross-check and the ratio test', () => {
    pins('match', (add) => {
      add('match', tensorOf([V.matchDescriptors(Q, T)]))
      add('cross', tensorOf([V.matchDescriptors(Q, T, { crossCheck: true })]))
      add('l1-cross', tensorOf([V.matchDescriptors(Q, T, { norm: 'l1', crossCheck: true })]))
      add('ratio', tensorOf([V.ratioTestMatch(Q, T)]))
      add('ratio-hamming', tensorOf([V.ratioTestMatch(bytes, train, { norm: 'hamming', ratio: 0.9 })]))
      add('one-train', tensorOf([V.ratioTestMatch(Q, [T[0] as number[]])]))
    })
  })

  it('NaN in a descriptor and descriptors of different lengths', () => {
    const withNan = T.map((r, i) => (i % 7 === 3 ? r.map((v, j) => (j === 2 ? Number.NaN : v)) : r))
    pins('knn/nan', (add) => {
      add('nan', tensorOf(V.knnMatch(Q, withNan, 3)))
      add(
        'distance',
        fromStorage(
          Float64Array.from([
            V.descriptorDistance([1, 2, 3], [4, 6, 3]),
            V.descriptorDistance([1, 2], [4, 6], 'l1'),
            V.descriptorDistance([255, 1], [0, 3], 'hamming'),
          ]),
          [3],
          'float64',
        ),
      )
    })
    expect(() => V.descriptorDistance([1], [1, 2])).toThrow()
  })
})

/** The matches as one flat tensor: query, train and distance of each, with the lengths of the lists. */
function tensorOf(
  lists: readonly (readonly { queryIdx: number; trainIdx: number; distance: number }[])[],
): Tensor<'float64'> {
  const out: number[] = []
  for (const l of lists) {
    out.push(-l.length)
    for (const m of l) out.push(m.queryIdx, m.trainIdx, m.distance)
  }
  return fromStorage(Float64Array.from(out), [out.length], 'float64')
}
