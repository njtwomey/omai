// The matrix-profile family pinned bit for bit: the diagonal kernel (STUMP, SCRIMP) computed four covariance terms through closures
// at every pair and inserted each correlation through a generic top-k; the row writer (STOMP, STAMP) inserted each distance through
// the same top-k and scanned the row twice more for the left and right neighbours. With k = 1 they now keep a running best, and the
// covariance terms are computed once per window. Each pin is a hash of every state of a run, of its tape, or of a result (distances
// and indices, bit for bit). The pins were taken from the code before the change; a failure lists them. The series have flat
// stretches (constant windows), a missing sample, equal distances (values on a coarse grid) and repeated shapes.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf, tapePin, trajectoryPin } from '../../testing/pins.ts'
import { key, normal, uniform } from '../random/index.ts'
import { mass, subsequenceStats } from '../signal/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  discords,
  type MatrixProfile,
  motifs,
  mpdist,
  mstump,
  mstumpAlgorithm,
  prescrump,
  scrump,
  scrumpAlgorithm,
  snippets,
  stamp,
  stampAlgorithm,
  stomp,
  stompAlgorithm,
  stump,
  stumpAlgorithm,
  stumpiInit,
  stumpiUpdate,
} from './index.ts'

const PINS: Record<string, string> = {
  'stump/plain/k1': '23bc18e49ab63380',
  'stump/plain/k3': 'e0defdeb7bfc3a57',
  'stump/plain/batch': '13 converged 5cf59bc9a9aaad21',
  'stump/flat/k1': 'fd4535883bad8b72',
  'stump/flat/k3': '87f297e3a0780523',
  'stump/flat/batch': '12 converged b5581fa7756766c7',
  'stump/ties/k1': 'a3c323dba68585c3',
  'stump/ties/k3': '1d03c0daf97fa32c',
  'stump/ties/batch': '10 converged bdf9f2f4a43e5854',
  'stump/ab/k1': '6bd197de9f3539e4',
  'stump/ab/k2': '5e5cfe551b757bd3',
  'stump/ba/k1': 'd580023c93ac34ec',
  'stump/ab-flat/k1': '1984d82f538e4de3',
  'stump/ba-flat/k1': 'c60c73a18a5dcb97',
  'stump/tape': '10 converged 8114b8d62b45793c',
  'stump/tape-k2': '10 converged 65102c8d266d238f',
  'aamp/k1': 'e8a9efb0c130f438',
  'aamp/k2': 'c7f4c68ad1ab19da',
  'aamp/p1.5': '9f5629bb516a5c91',
  'aamp/ab': '53408de392be295f',
  'aamp/states': '9 converged 6fa3d38adbcd68b0',
  'prescrump/k1': 'cc356da7e22ecb7b',
  'prescrump/k2': '39c92f5ffea0705d',
  'scrump/states': '9 converged 8ee339a6c5443cd6',
  'scrump/states-k2': '10 converged 195e0c87bdc3cc21',
  'scrump/no-pre': '9 converged 18fe85b103a96615',
  'scrump/exact': '777b9ca605d8f848',
  'scrump/ab': 'c9839c513092c53f',
  'scrump/aamp': '06fb69024c64d256',
  'stomp/plain/k1': 'ae1a8c55c219d7f1',
  'stomp/plain/k3': '8e85a30d6675e9a5',
  'stomp/plain/states': '9 converged 9ac90c1c1fa1f436',
  'stamp/plain/k1': 'ae1a8c55c219d7f1',
  'stamp/plain/part': '283c8a8e8e670e64',
  'stamp/plain/states': '8 converged b8ee331a5fab6200',
  'stomp/flat/k1': '73525c5239994e62',
  'stomp/flat/k3': '8d23667a6efc4b90',
  'stomp/flat/states': '8 converged 9da55c558e0d2ad5',
  'stamp/flat/k1': '73525c5239994e62',
  'stamp/flat/part': '1537f4bdc64cf475',
  'stamp/flat/states': '7 converged 838eb239b0e6b253',
  'stomp/ties/k1': 'bdc556a29f9e308c',
  'stomp/ties/k3': '505f48185021f11c',
  'stomp/ties/states': '8 converged ecdab2b7fdbcc085',
  'stamp/ties/k1': 'bdc556a29f9e308c',
  'stamp/ties/part': '4749f42002845e1c',
  'stamp/ties/states': '7 converged 6e10c9d024c4d762',
  'stomp/ab': 'c9839c513092c53f',
  'stomp/ab-k2': 'b47e1ff469d0c580',
  'stamp/ab': 'c9839c513092c53f',
  'stamp/aamp': '58b341665060037c',
  'stamp/exclusion0': '95acd4b11efabefd',
  'stomp/tape': '10 converged 03236a02d7c3dfce',
  'stamp/tape': '10 converged 6f9b26d693f994d8',
  'mstump/0': 'd5d09c7a733777b4',
  'mstump/1': '7fefe02912366ab7',
  'mstump/2': 'd5f88e1f493c9f1d',
  'mstump/3': '076f55748184da4c',
  'mstump/states': '9 converged b94509fe003d44ac',
  'mpdist/ab': '9ef82806627ea62e',
  'mpdist/k': 'a8791e9eedd87b00',
  snippets: '976383fa7763c3ba',
  motifs: '50c8b13d6268abf7',
  discords: '71502483f54a3423',
  'stumpi/k1': 'cd60042810c94d62',
  'stumpi/k2': 'fd2164ca41ef64cc',
  'stumpi/grow': '0c77ab62f51ed612',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** Numbers as text with the sign of a zero and the non-finite numbers kept. */
function bits(xs: ArrayLike<number>): string {
  let out = ''
  for (let i = 0; i < xs.length; i++) {
    const v = xs[i] as number
    out += Object.is(v, -0) ? '-0,' : `${v},`
  }
  return out
}

/** A profile as one hash: distances, indices and the left and right neighbours. */
function profilePin(p: MatrixProfile): string {
  return hashOf(
    [p.m, p.k, p.exclusion, bits(p.P), bits(p.I), bits(p.PL), bits(p.IL), bits(p.PR), bits(p.IR)].join('\n'),
  )
}

/** A series of a repeated shape with noise on a coarse grid, a flat stretch, and a missing sample when asked. */
function series(seed: number, n: number, options: { readonly flat?: boolean; readonly gap?: boolean } = {}): number[] {
  const noise = toFlat(normal(key(seed), [n]))
  const out = Array.from(noise, (v, i) => Math.round((Math.sin(i / 3) * 2 + (i % 17 < 6 ? 3 : 0) + 0.4 * v) * 4) / 4)
  if (options.flat) for (let i = 40; i < 56; i++) out[i] = 1.25
  if (options.gap) out[70] = Number.NaN
  return out
}

const A = series(1, 120)
const B = series(2, 90)
const FLAT = series(3, 110, { flat: true, gap: true })
const TIES = Array.from(toFlat(uniform(key(4), [100])), (v) => Math.floor(v * 4))
const M = 8

describe('stump and scrump before the speed fix', () => {
  it('the diagonal kernel, normalised: k = 1, k = 3, an AB-join, flat and missing data, ties', () => {
    for (const [name, t] of [
      ['plain', A],
      ['flat', FLAT],
      ['ties', TIES],
    ] as const) {
      pin(`stump/${name}/k1`, profilePin(stump(t, M)))
      pin(`stump/${name}/k3`, profilePin(stump(t, M, { k: 3 })))
      pin(`stump/${name}/batch`, trajectoryPin(stumpAlgorithm(t, M, { batch: 9 }), 100))
    }
    pin('stump/ab/k1', profilePin(stump(A, M, { tB: B })))
    pin('stump/ab/k2', profilePin(stump(A, M, { tB: B, k: 2 })))
    pin('stump/ba/k1', profilePin(stump(B, M, { tB: A })))
    pin('stump/ab-flat/k1', profilePin(stump(FLAT, M, { tB: B })))
    pin('stump/ba-flat/k1', profilePin(stump(B, M, { tB: FLAT })))
    pin('stump/tape', tapePin(stumpAlgorithm(A, M), 100))
    pin('stump/tape-k2', tapePin(stumpAlgorithm(FLAT, M, { k: 2 }), 100))
  })

  it('the diagonal kernel, not normalised', () => {
    pin('aamp/k1', profilePin(stump(A, M, { normalize: false })))
    pin('aamp/k2', profilePin(stump(FLAT, M, { normalize: false, k: 2 })))
    pin('aamp/p1.5', profilePin(stump(A, M, { normalize: false, p: 1.5 })))
    pin('aamp/ab', profilePin(stump(A, M, { normalize: false, tB: B })))
    pin('aamp/states', trajectoryPin(stumpAlgorithm(TIES, M, { normalize: false, batch: 11 }), 100))
  })

  it('SCRIMP++ and PreSCRIMP', () => {
    pin('prescrump/k1', profilePin(prescrump(A, M, { key: key(5) })))
    pin('prescrump/k2', profilePin(prescrump(FLAT, M, { key: key(5), k: 2, s: 3 })))
    pin('scrump/states', trajectoryPin(scrumpAlgorithm(A, M, { percentage: 0.3 }), 100))
    pin('scrump/states-k2', trajectoryPin(scrumpAlgorithm(FLAT, M, { percentage: 0.5, k: 2 }), 100))
    pin('scrump/no-pre', trajectoryPin(scrumpAlgorithm(A, M, { percentage: 0.4, preScrump: false }), 100))
    pin('scrump/exact', profilePin(scrump(TIES, M, { percentage: 1 })))
    pin('scrump/ab', profilePin(scrump(A, M, { tB: B, percentage: 0.6 })))
    pin('scrump/aamp', profilePin(scrump(A, M, { normalize: false, percentage: 0.5 })))
  })
})

describe('stomp and stamp before the speed fix', () => {
  it('the row writer: k = 1, k = 3, AB-joins, flat and missing data, ties', () => {
    for (const [name, t] of [
      ['plain', A],
      ['flat', FLAT],
      ['ties', TIES],
    ] as const) {
      pin(`stomp/${name}/k1`, profilePin(stomp(t, M)))
      pin(`stomp/${name}/k3`, profilePin(stomp(t, M, { k: 3 })))
      pin(`stomp/${name}/states`, trajectoryPin(stompAlgorithm(t, M, { batch: 13 }), 100))
      pin(`stamp/${name}/k1`, profilePin(stamp(t, M, { key: key(6) })))
      pin(`stamp/${name}/part`, profilePin(stamp(t, M, { key: key(6), percentage: 0.4 })))
      pin(`stamp/${name}/states`, trajectoryPin(stampAlgorithm(t, M, { batch: 15 }), 100))
    }
    pin('stomp/ab', profilePin(stomp(A, M, { tB: B })))
    pin('stomp/ab-k2', profilePin(stomp(B, M, { tB: FLAT, k: 2 })))
    pin('stamp/ab', profilePin(stamp(A, M, { tB: B, key: key(7) })))
    pin('stamp/aamp', profilePin(stamp(A, M, { normalize: false, key: key(7) })))
    pin('stamp/exclusion0', profilePin(stamp(TIES, M, { exclusion: 0, key: key(7) })))
    pin('stomp/tape', tapePin(stompAlgorithm(A, M), 100))
    pin('stamp/tape', tapePin(stampAlgorithm(FLAT, M), 100))
  })

  it('the multidimensional profile', () => {
    const rows = [A.slice(0, 80), series(8, 80), series(9, 80, { flat: true })]
    const opts = [{}, { include: [1] }, { discords: true }, { include: [2, 0], batch: 5 }]
    opts.forEach((o, i) => {
      const p = mstump(rows, M, o)
      pin(`mstump/${i}`, hashOf(`${bits(p.P)}\n${bits(p.I)}`))
    })
    pin('mstump/states', trajectoryPin(mstumpAlgorithm(rows, M, { batch: 9 }), 100))
  })
})

describe('what is built on the profiles, before the speed fix', () => {
  it('mpdist, snippets, motifs, discords and the incremental profile', () => {
    pin('mpdist/ab', hashOf(String(mpdist(A, B, M))))
    pin('mpdist/k', hashOf(String(mpdist(FLAT, A, M, { k: 12 }))))
    const sn = snippets(A, M, 2)
    pin(
      'snippets',
      hashOf(JSON.stringify(sn, (_, v: unknown) => (ArrayBuffer.isView(v) ? Array.from(v as unknown as number[]) : v))),
    )
    const p = stump(A, M)
    pin('motifs', hashOf(JSON.stringify(motifs(A, p.P))))
    pin('discords', hashOf(JSON.stringify(discords(p.P, M))))
    for (const k of [1, 2]) {
      let state = stumpiInit(A.slice(0, 60), M, { k })
      for (let i = 60; i < 70; i++) state = stumpiUpdate(state, A[i] as number)
      state = stumpiUpdate(state, Number.NaN)
      for (let i = 70; i < 75; i++) state = stumpiUpdate(state, A[i] as number)
      pin(`stumpi/k${k}`, profilePin(state.profile))
    }
    let grow = stumpiInit(FLAT.slice(0, 60), M, { egress: false })
    for (let i = 60; i < 80; i++) grow = stumpiUpdate(grow, FLAT[i] as number)
    pin('stumpi/grow', profilePin(grow.profile))
  })
})

describe('mass with the statistics of the series given once', () => {
  it('gives the distances it gives without them, bit for bit, and refuses statistics of another window or series', () => {
    const t = Float64Array.from(FLAT)
    const stats = subsequenceStats(t, M)
    for (const start of [0, 17, 45, 90]) {
      const q = t.slice(start, start + M)
      expect(bits(mass(q, t, { stats })), `query at ${start}`).toBe(bits(mass(q, t)))
    }
    expect(() => mass(t.slice(0, M + 1), t, { stats })).toThrow(/another window/)
    expect(() => mass(t.slice(0, M), t.slice(0, 80), { stats })).toThrow(/another window/)
  })
})
