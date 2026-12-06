// The matrix-profile family against the definition, written out as brute force: every window of a series is compared with every
// other, z-normalised (a constant window is at distance 0 from another constant window and sqrt(m) from any other, the convention
// of the profile) or raw (the p-norm), windows with a missing sample are at infinity from everything, and a self-join leaves out the
// trivial matches within ceil(m / 4). From that distance table come the k nearest neighbours of each window and its nearest to the
// left and to the right; a profile must hold those distances, and every index it reports must be a window at the distance reported
// (equal distances leave the index free, so the index is checked by its distance, not its value). The diagonal, row and random-order
// algorithms, the incremental profile, MPdist and the snippets are all held to that table; the motifs, discords and the planted
// pattern are held to a planted truth. The series sit on a coarse grid, with flat stretches, a missing sample and many ties.
import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { mass, subsequenceStats } from '../signal/index.ts'
import { toFlat } from '../tensor/index.ts'
import { iterate } from '../trace/index.ts'
import {
  discords,
  type MatrixProfile,
  match,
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
const TOL = 1e-6

/** The distances of a join as a table: row i the window i of a, column j the window j of b. */
interface Join {
  readonly D: number[][]
  readonly self: boolean
  readonly exclusion: number
}

interface JoinOptions {
  readonly normalize?: boolean
  readonly p?: number
  readonly exclusion?: number
}

type Run = { profile: MatrixProfile }[]

function windowsOf(t: readonly number[], m: number): number[][] {
  return Array.from({ length: t.length - m + 1 }, (_, i) => t.slice(i, i + m))
}

const isFlat = (w: readonly number[]): boolean => w.every((v) => v === w[0])
const isPresent = (w: readonly number[]): boolean => w.every((v) => Number.isFinite(v))
const at = <T>(xs: ArrayLike<T>, i: number): T => xs[i] as T

function zscore(w: readonly number[]): number[] {
  const mean = w.reduce((a, v) => a + v, 0) / w.length
  const sd = Math.sqrt(w.reduce((a, v) => a + (v - mean) ** 2, 0) / w.length)
  return w.map((v) => (v - mean) / sd)
}

/** The distance of two windows by definition. */
function windowDistance(x: readonly number[], y: readonly number[], normalize: boolean, p: number): number {
  if (!isPresent(x) || !isPresent(y)) return Number.POSITIVE_INFINITY
  if (!normalize) return x.reduce((a, v, q) => a + Math.abs(v - at(y, q)) ** p, 0) ** (1 / p)
  const fx = isFlat(x)
  const fy = isFlat(y)
  if (fx && fy) return 0
  if (fx || fy) return Math.sqrt(x.length)
  const zx = zscore(x)
  const zy = zscore(y)
  return Math.sqrt(zx.reduce((a, v, q) => a + (v - at(zy, q)) ** 2, 0))
}

function join(a: readonly number[], b: readonly number[] | undefined, m: number, o: JoinOptions = {}): Join {
  const wa = windowsOf(a, m)
  const wb = b === undefined ? wa : windowsOf(b, m)
  const normalize = o.normalize ?? true
  const p = o.p ?? 2
  return {
    D: wa.map((x) => wb.map((y) => windowDistance(x, y, normalize, p))),
    self: b === undefined,
    exclusion: b === undefined ? (o.exclusion ?? Math.ceil(m / 4)) : 0,
  }
}

/** The windows a window may be matched with, nearest first (a tie in the order of the window). */
function neighbours(j: Join, i: number): { d: number; at: number }[] {
  return at(j.D, i)
    .map((d, index) => ({ d, at: index }))
    .filter((c) => Number.isFinite(c.d) && !(j.self && Math.abs(c.at - i) <= j.exclusion))
    .sort((x, y) => x.d - y.d || x.at - y.at)
}

const nearest = (j: Join, i: number): number => neighbours(j, i)[0]?.d ?? Number.POSITIVE_INFINITY

function near(got: number, want: number, label: string): void {
  if (!Number.isFinite(want)) expect(got, label).toBe(want)
  else expect(Math.abs(got - want), `${label}: ${got} against ${want}`).toBeLessThanOrEqual(TOL)
}

/** Every reported neighbour is a legal window at the distance reported, and the distances are the k smallest. */
function expectProfile(p: MatrixProfile, j: Join, k: number, label: string): void {
  const l = j.D.length
  expect(p.P.length, label).toBe(l * k)
  for (let i = 0; i < l; i++) {
    const all = neighbours(j, i)
    const seen = new Set<number>()
    for (let q = 0; q < k; q++) {
      const want = all[q]?.d ?? Number.POSITIVE_INFINITY
      const got = at(p.P, i * k + q)
      const index = at(p.I, i * k + q)
      near(got, want, `${label} P[${i}][${q}]`)
      if (!Number.isFinite(want)) expect(index, `${label} I[${i}][${q}]`).toBe(-1)
      else {
        expect(
          all.some((c) => c.at === index),
          `${label} I[${i}][${q}] = ${index} is a legal neighbour`,
        ).toBe(true)
        near(at(at(j.D, i), index), got, `${label} distance to I[${i}][${q}]`)
        expect(seen.has(index), `${label} I[${i}] repeats ${index}`).toBe(false)
        seen.add(index)
      }
    }
    if (!j.self) continue
    const left = all.filter((c) => c.at < i)[0]
    const right = all.filter((c) => c.at > i)[0]
    near(at(p.PL, i), left?.d ?? Number.POSITIVE_INFINITY, `${label} PL[${i}]`)
    near(at(p.PR, i), right?.d ?? Number.POSITIVE_INFINITY, `${label} PR[${i}]`)
    if (left === undefined) expect(p.IL[i], `${label} IL[${i}]`).toBe(-1)
    else {
      expect(at(p.IL, i), `${label} IL[${i}]`).toBeLessThan(i)
      near(at(at(j.D, i), at(p.IL, i)), left.d, `${label} distance to IL[${i}]`)
    }
    if (right === undefined) expect(p.IR[i], `${label} IR[${i}]`).toBe(-1)
    else {
      expect(at(p.IR, i), `${label} IR[${i}]`).toBeGreaterThan(i)
      near(at(at(j.D, i), at(p.IR, i)), right.d, `${label} distance to IR[${i}]`)
    }
  }
}

/** A partial profile: never below the exact one, and every neighbour it reports at the distance it reports. Returns the rows that are exact. */
function expectUpperBound(p: MatrixProfile, j: Join, label: string): number {
  const k = p.k
  let exact = 0
  for (let i = 0; i < j.D.length; i++) {
    const all = neighbours(j, i)
    for (let q = 0; q < k; q++) {
      const best = all[q]?.d ?? Number.POSITIVE_INFINITY
      const got = at(p.P, i * k + q)
      expect(got, `${label} P[${i}][${q}]`).toBeGreaterThanOrEqual(best - TOL)
      const index = at(p.I, i * k + q)
      if (Number.isFinite(got)) {
        expect(
          all.some((c) => c.at === index),
          `${label} I[${i}][${q}] is a legal neighbour`,
        ).toBe(true)
        near(at(at(j.D, i), index), got, `${label} distance to I[${i}][${q}]`)
      } else expect(index, `${label} I[${i}][${q}]`).toBe(-1)
    }
    if (Math.abs(at(p.P, i * k) - nearest(j, i)) <= TOL || at(p.P, i * k) === nearest(j, i)) exact++
  }
  return exact
}

/** The profile after every step of an algorithm, up to its end. */
function states(alg: Parameters<typeof iterate>[0], maxSteps = 100): Run {
  const out: Run = []
  for (const s of iterate(alg, { maxSteps })) out.push({ profile: (s.state as { profile: MatrixProfile }).profile })
  return out
}

const last = (run: Run): MatrixProfile => (run.at(-1) as { profile: MatrixProfile }).profile

/** Along a run the distances only fall (rows of a top-k are ascending, so each entry falls too). */
function expectFalling(run: Run, label: string): void {
  for (let s = 1; s < run.length; s++) {
    const before = at(run, s - 1).profile.P
    const after = at(run, s).profile.P
    for (let i = 0; i < after.length; i++)
      expect(at(after, i), `${label} step ${s} entry ${i}`).toBeLessThanOrEqual(at(before, i) + 1e-12)
  }
}

const CASES: readonly (readonly [string, number[]])[] = [
  ['plain', A],
  ['flat and missing', FLAT],
  ['ties', TIES],
]

describe('the diagonal kernel (STUMP) is the brute-force profile', () => {
  it.each(CASES)('%s series: k = 1 and k = 3, with the left and right neighbours', (name, t) => {
    const j = join(t, undefined, M)
    expectProfile(stump(t, M), j, 1, `${name} k1`)
    expectProfile(stump(t, M, { k: 3 }), j, 3, `${name} k3`)
  })

  it('AB-joins, both ways round, with flat and missing data', () => {
    expectProfile(stump(A, M, { tB: B }), join(A, B, M), 1, 'A to B')
    expectProfile(stump(A, M, { tB: B, k: 2 }), join(A, B, M), 2, 'A to B k2')
    expectProfile(stump(B, M, { tB: A }), join(B, A, M), 1, 'B to A')
    expectProfile(stump(FLAT, M, { tB: B }), join(FLAT, B, M), 1, 'FLAT to B')
    expectProfile(stump(B, M, { tB: FLAT }), join(B, FLAT, M), 1, 'B to FLAT')
  })

  it('a batch per step: the distances only fall, and the last state is the profile', () => {
    for (const [name, t] of CASES) {
      const run = states(stumpAlgorithm(t, M, { batch: 9 }))
      expect(run.length, name).toBeGreaterThan(5)
      expectFalling(run, name)
      expectProfile(last(run), join(t, undefined, M), 1, `${name} last`)
    }
    const k2 = states(stumpAlgorithm(FLAT, M, { k: 2, batch: 7 }))
    expectFalling(k2, 'k2')
    expectProfile(last(k2), join(FLAT, undefined, M), 2, 'k2 last')
  })

  it('a shape repeated, scaled and shifted, is at distance 0 from itself and is its own nearest neighbour', () => {
    const shape = [0, 3, 1, 4, 1, 5, 9, 2]
    const t = Array.from(toFlat(uniform(key(41), [60])), (v) => v * 10)
    for (const [q, v] of shape.entries()) {
      t[5 + q] = v
      t[40 + q] = 2.5 * v + 7
    }
    const p = stump(t, M)
    expect(at(p.P, 5)).toBeLessThan(1e-6)
    expect(p.I[5]).toBe(40)
    expect(at(p.P, 40)).toBeLessThan(1e-6)
    expect(p.I[40]).toBe(5)
    expect(p.IR[5]).toBe(40)
    expect(p.IL[40]).toBe(5)
  })
})

describe('the raw p-norm profile (AAMP)', () => {
  it('equals brute force for p = 2, p = 1.5, with k = 2, with an AB-join, and run in steps', () => {
    expectProfile(stump(A, M, { normalize: false }), join(A, undefined, M, { normalize: false }), 1, 'p2')
    expectProfile(
      stump(FLAT, M, { normalize: false, k: 2 }),
      join(FLAT, undefined, M, { normalize: false }),
      2,
      'FLAT k2',
    )
    expectProfile(
      stump(A, M, { normalize: false, p: 1.5 }),
      join(A, undefined, M, { normalize: false, p: 1.5 }),
      1,
      'p1.5',
    )
    expectProfile(stump(A, M, { normalize: false, tB: B }), join(A, B, M, { normalize: false }), 1, 'AB')
    const run = states(stumpAlgorithm(TIES, M, { normalize: false, batch: 11 }))
    expectFalling(run, 'aamp states')
    expectProfile(last(run), join(TIES, undefined, M, { normalize: false }), 1, 'aamp last')
  })

  it('sees the level that the normalised profile does not: a series lifted by c is at most c sqrt(m) from itself', () => {
    const base = Array.from(toFlat(uniform(key(42), [40])), (v) => v * 3)
    const lifted = base.map((v) => v + 2)
    const raw = stump(base, M, { normalize: false, tB: lifted })
    for (const d of raw.P) expect(d).toBeLessThanOrEqual(2 * Math.sqrt(M) + 1e-9)
    for (const d of stump(base, M, { normalize: false, tB: base }).P) expect(d).toBeLessThan(1e-6)
    for (const d of stump(base, M, { tB: lifted }).P) expect(d).toBeLessThan(1e-5)
  })
})

describe('the row algorithms (STOMP and STAMP)', () => {
  it.each(CASES)('%s series: STOMP with k = 1 and k = 3, STAMP with every row', (name, t) => {
    const j = join(t, undefined, M)
    expectProfile(stomp(t, M), j, 1, `${name} stomp`)
    expectProfile(stomp(t, M, { k: 3 }), j, 3, `${name} stomp k3`)
    expectProfile(stamp(t, M, { key: key(6) }), j, 1, `${name} stamp`)
    const run = states(stompAlgorithm(t, M, { batch: 13 }))
    expectFalling(run, `${name} stomp states`)
    expectProfile(last(run), j, 1, `${name} stomp last`)
    const ran = states(stampAlgorithm(t, M, { batch: 15 }))
    expectFalling(ran, `${name} stamp states`)
    expectProfile(last(ran), j, 1, `${name} stamp last`)
  })

  it('AB-joins, a raw profile, and no exclusion zone', () => {
    expectProfile(stomp(A, M, { tB: B }), join(A, B, M), 1, 'stomp AB')
    expectProfile(stomp(B, M, { tB: FLAT, k: 2 }), join(B, FLAT, M), 2, 'stomp AB k2')
    expectProfile(stamp(A, M, { tB: B, key: key(7) }), join(A, B, M), 1, 'stamp AB')
    expectProfile(
      stamp(A, M, { normalize: false, key: key(7) }),
      join(A, undefined, M, { normalize: false }),
      1,
      'stamp raw',
    )
    expectProfile(
      stamp(TIES, M, { exclusion: 0, key: key(7) }),
      join(TIES, undefined, M, { exclusion: 0 }),
      1,
      'stamp no zone',
    )
  })

  it('a part of the rows leaves an upper bound that is exact on at least the rows evaluated', () => {
    for (const [name, t] of CASES) {
      const p = stamp(t, M, { key: key(6), percentage: 0.4 })
      const exact = expectUpperBound(p, join(t, undefined, M), `${name} part`)
      expect(exact, name).toBeGreaterThanOrEqual(Math.ceil(0.4 * p.PL.length))
    }
  })
})

describe('SCRIMP++ and PreSCRIMP', () => {
  it('PreSCRIMP gives upper bounds, and with every row sampled the exact profile', () => {
    expectUpperBound(prescrump(A, M, { key: key(5) }), join(A, undefined, M), 'prescrump')
    expectUpperBound(prescrump(FLAT, M, { key: key(5), k: 2, s: 3 }), join(FLAT, undefined, M), 'prescrump k2')
    for (const [name, t] of CASES) {
      const exact = prescrump(t, M, { key: key(5), s: 1 })
      const j = join(t, undefined, M)
      for (let i = 0; i < j.D.length; i++) near(at(exact.P, i), nearest(j, i), `${name} s=1 P[${i}]`)
    }
  })

  it('a part of the diagonals gives upper bounds that fall step by step, and all of them the exact profile', () => {
    const j = join(A, undefined, M)
    const run = states(scrumpAlgorithm(A, M, { percentage: 0.3 }))
    expectFalling(run, 'scrump')
    expectUpperBound(last(run), j, 'scrump 0.3')
    const unseeded = states(scrumpAlgorithm(A, M, { percentage: 0.4, preScrump: false }))
    expectFalling(unseeded, 'scrump unseeded')
    expectUpperBound(last(unseeded), j, 'scrump 0.4 unseeded')
    const k2 = states(scrumpAlgorithm(FLAT, M, { percentage: 0.5, k: 2 }))
    expectFalling(k2, 'scrump k2')
    expectUpperBound(last(k2), join(FLAT, undefined, M), 'scrump k2 0.5')
    expectProfile(scrump(TIES, M, { percentage: 1 }), join(TIES, undefined, M), 1, 'scrump all')
    expectProfile(scrump(A, M, { tB: B, percentage: 1 }), join(A, B, M), 1, 'scrump AB all')
    const raw = join(A, undefined, M, { normalize: false })
    expectProfile(scrump(A, M, { normalize: false, percentage: 1 }), raw, 1, 'scrump raw all')
    expectUpperBound(scrump(A, M, { tB: B, percentage: 0.6 }), join(A, B, M), 'scrump AB 0.6')
    expectUpperBound(scrump(A, M, { normalize: false, percentage: 0.5 }), raw, 'scrump raw 0.5')
  })
})

describe('the incremental profile', () => {
  it('without egress it is the profile of the grown series, with a missing sample appended', () => {
    for (const k of [1, 2]) {
      let state = stumpiInit(A.slice(0, 60), M, { k, egress: false })
      const grown = A.slice(0, 60)
      for (let i = 60; i < 70; i++) {
        state = stumpiUpdate(state, at(A, i))
        grown.push(at(A, i))
      }
      state = stumpiUpdate(state, Number.NaN)
      grown.push(Number.NaN)
      for (let i = 70; i < 75; i++) {
        state = stumpiUpdate(state, at(A, i))
        grown.push(at(A, i))
      }
      const j = join(grown, undefined, M)
      for (let i = 0; i < j.D.length; i++)
        for (let q = 0; q < k; q++)
          near(
            at(state.profile.P, i * k + q),
            neighbours(j, i)[q]?.d ?? Number.POSITIVE_INFINITY,
            `k${k} P[${i}][${q}]`,
          )
    }
  })

  it('a flat series grown value by value gives the profile of every length it passes through', () => {
    let grow = stumpiInit(FLAT.slice(0, 60), M, { egress: false })
    for (let i = 60; i < 80; i++) {
      grow = stumpiUpdate(grow, at(FLAT, i))
      if (i % 5 !== 0) continue
      const j = join(FLAT.slice(0, i + 1), undefined, M)
      for (let w = 0; w < j.D.length; w++) near(at(grow.profile.P, w), nearest(j, w), `length ${i + 1} window ${w}`)
    }
  })

  it('with egress each row keeps a neighbour at the distance it reports, in the coordinates of the whole stream', () => {
    let state = stumpiInit(A.slice(0, 60), M)
    for (let i = 60; i < 90; i++) state = stumpiUpdate(state, at(A, i))
    const whole = join(A.slice(0, 90), undefined, M)
    const now = join(A.slice(30, 90), undefined, M)
    const l = state.profile.P.length
    expect(l).toBe(60 - M + 1)
    for (let i = 0; i < l; i++) {
      const index = at(state.profile.I, i)
      const got = at(state.profile.P, i)
      expect(index).toBeGreaterThanOrEqual(0)
      near(at(at(whole.D, i + 30), index), got, `row ${i} distance`)
      // Every pair of windows still present has met, so a row is at least as near as the nearest of them.
      expect(got).toBeLessThanOrEqual(nearest(now, i) + TOL)
    }
  })
})

describe('the multidimensional profile', () => {
  const rows = [A.slice(0, 80), series(8, 80), series(9, 80, { flat: true })]
  const joins = rows.map((r) => join(r, undefined, M))
  const l = 80 - M + 1

  /** By definition: for each window the nearest window by the mean of its k smallest per-dimension distances (included dimensions first). */
  function reference(include: readonly number[], descending: boolean): number[][] {
    const rest = rows.map((_, d) => d).filter((d) => !include.includes(d))
    const distance = (d: number, i: number, j: number): number => at(at(at(joins, d).D, i), j)
    return Array.from({ length: rows.length }, (_, r) =>
      Array.from({ length: l }, (_, i) => {
        let best = Number.POSITIVE_INFINITY
        for (let j = 0; j < l; j++) {
          if (Math.abs(i - j) <= Math.ceil(M / 4)) continue
          const sorted = rest.map((d) => distance(d, i, j)).sort((x, y) => (descending ? y - x : x - y))
          const order = [...include.map((d) => distance(d, i, j)), ...sorted]
          best = Math.min(best, order.slice(0, r + 1).reduce((a, v) => a + v, 0) / (r + 1))
        }
        return best
      }),
    )
  }

  it.each([
    ['plain', {}, [], false],
    ['one dimension included', { include: [1] }, [1], false],
    ['discords', { discords: true }, [], true],
    ['two included and batched', { include: [2, 0], batch: 5 }, [2, 0], false],
  ] as const)('%s: row k is the mean of the k best dimensions', (_name, options, include, descending) => {
    const p = mstump(rows, M, options)
    const want = reference(include, descending)
    for (let r = 0; r < rows.length; r++)
      for (let i = 0; i < l; i++) near(at(p.P, r * l + i), at(at(want, r), i), `row ${r} window ${i}`)
  })

  it('the batch size does not change the profile', () => {
    let final: { P: Float64Array; I: Int32Array } | undefined
    for (const s of iterate(mstumpAlgorithm(rows, M, { batch: 9 }), { maxSteps: 100 }))
      final = s.state as { P: Float64Array; I: Int32Array }
    const once = mstump(rows, M)
    expect(Array.from(final?.P ?? [])).toEqual(Array.from(once.P))
    expect(Array.from(final?.I ?? [])).toEqual(Array.from(once.I))
  })
})

describe('MPdist, snippets, motifs and discords', () => {
  /** MPdist by definition: the k-th smallest of the nearest distances of each window of one series in the other, both ways. */
  function mpdistRef(a: number[], b: number[], k: number | undefined, percentage = 0.05): number {
    const nearestOf = (x: Join): number[] => x.D.map((row) => Math.min(...row))
    const all = [...nearestOf(join(a, b, M)), ...nearestOf(join(b, a, M))]
    const rank = Math.min(
      k !== undefined ? Math.trunc(k) : Math.ceil(percentage * (a.length + b.length)),
      all.length - 1,
    )
    const sorted = all.sort((x, y) => x - y)
    const v = at(sorted, rank)
    if (Number.isFinite(v)) return v
    const finite = sorted.slice(0, rank).filter(Number.isFinite)
    return finite[finite.length - 1] ?? Number.POSITIVE_INFINITY
  }

  it('MPdist is the k-th smallest nearest distance of both joins, is symmetric, and is 0 for a series and its piece', () => {
    near(mpdist(A, B, M), mpdistRef(A, B, undefined), 'A B')
    near(mpdist(B, A, M), mpdist(A, B, M), 'symmetry')
    near(mpdist(FLAT, A, M, { k: 12 }), mpdistRef(FLAT, A, 12), 'FLAT A k = 12')
    near(mpdist(A, B, M, { percentage: 0.2 }), mpdistRef(A, B, undefined, 0.2), 'percentage')
    near(mpdist(A, A, M), 0, 'a series with itself')
    near(mpdist(A, A.slice(20, 80), M, { k: 40 }), 0, 'a piece')
  })

  it('snippets cover the series by the windows that are nearest, picked greedily by the area they leave', () => {
    const n = A.length
    const width = n - M + 1
    const whole = join(A, undefined, M)
    // With the inner window as long as the snippet, the MPdist profile of snippet i is the distance of its window to every window.
    const D = Array.from({ length: Math.floor(n / M) }, (_, i) =>
      Array.from({ length: width }, (_, c) => (c === i * M ? 0 : at(at(whole.D, i * M), c))),
    )
    const k = 3
    const q = Array.from({ length: width }, () => Number.POSITIVE_INFINITY)
    const picked: number[] = []
    const areas: number[] = []
    for (let r = 0; r < k; r++) {
      const area = (i: number): number => at(D, i).reduce((a, v, c) => a + Math.min(v, at(q, c)), 0)
      let best = 0
      for (let i = 1; i < D.length; i++) if (area(i) < area(best)) best = i
      picked.push(best)
      areas.push(area(best))
      for (let c = 0; c < width; c++) q[c] = Math.min(at(q, c), at(at(D, best), c))
    }
    const s = snippets(A, M, k)
    expect(s.indices).toEqual(picked.map((i) => i * M))
    for (let r = 0; r < k; r++) near(at(s.areas, r), at(areas, r), `area ${r}`)
    // Each position belongs to the first snippet nearest to it; fractions and regimes are those counts and runs.
    const owner = Array.from({ length: width }, (_, c) => {
      let best = 0
      for (let r = 1; r < k; r++) if (at(at(D, at(picked, r)), c) < at(at(D, at(picked, best)), c)) best = r
      return best
    })
    for (let r = 0; r < k; r++) near(at(s.fractions, r), owner.filter((o) => o === r).length / width, `fraction ${r}`)
    expect(s.fractions.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 12)
    const runs: [number, number, number][] = []
    let start = 0
    for (let c = 1; c <= width; c++)
      if (c === width || owner[c] !== owner[start]) {
        runs.push([at(owner, start), start, c])
        start = c
      }
    expect(s.regimes.slice().sort((x, y) => x[1] - y[1])).toEqual(runs)
    for (const [r, w] of s.snippets.entries())
      expect(Array.from(w)).toEqual(A.slice(at(picked, r) * M, at(picked, r) * M + M))
  })

  it('two regimes of a series are each covered by a snippet of their own', () => {
    const t = Array.from({ length: 96 }, (_, i) => (i < 48 ? Math.round(Math.sin(i * 0.9) * 8) : i - 48))
    const s = snippets(t, 8, 2)
    const ownerOf = (c: number): number =>
      (s.regimes.find(([, from, to]) => c >= from && c < to) as [number, number, number])[0]
    // The window of the first regime covers its early positions, the one of the second regime its late ones.
    expect(at(s.indices, ownerOf(8))).toBeLessThan(48)
    expect(at(s.indices, ownerOf(80))).toBeGreaterThanOrEqual(48)
    expect(at(s.fractions, 0) + at(s.fractions, 1)).toBeCloseTo(1, 12)
  })

  it('motifs and matches find a pattern planted three times, at other scales and levels, in noise', () => {
    const pattern = [0, 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    const t = Array.from(toFlat(uniform(key(51), [110])), (v) => v * 12 - 6)
    const planted: [number, number, number][] = [
      [10, 1, 0],
      [45, 2.5, 7],
      [80, 0.5, -3],
    ]
    for (const [s, scale, level] of planted) for (const [q, v] of pattern.entries()) t[s + q] = scale * v + level
    const m = pattern.length
    const found = motifs(t, stump(t, m).P, { maxDistance: 0.01, maxMatches: 5 })
    expect(found.indices).toHaveLength(1)
    expect(
      at(found.indices, 0)
        .filter((i) => i >= 0)
        .sort((x, y) => x - y),
    ).toEqual([10, 45, 80])
    for (const d of at(found.distances, 0).filter(Number.isFinite)) expect(d).toBeLessThan(0.01)
    const hits = match(pattern, t, { maxDistance: 0.01 })
    expect(hits.map((h) => h.index).sort((x, y) => x - y)).toEqual([10, 45, 80])
    expect(hits.map((h) => h.distance)).toEqual(hits.map((h) => h.distance).sort((x, y) => x - y))
    // The same windows by brute force: those within the threshold of the pattern.
    const brute = join(t, pattern, m).D.map((row, i) => ({ d: at(row, 0), i }))
    expect(brute.filter((c) => c.d < 0.01).map((c) => c.i)).toEqual([10, 45, 80])
  })

  it('the discord is the window with the nearest neighbour farthest away', () => {
    const t = Array.from({ length: 140 }, (_, i) => Math.sin((i * 2 * Math.PI) / 16))
    for (let i = 100; i < 104; i++) t[i] = 3 - (i - 100)
    const p = stump(t, 16)
    const d = discords(p.P, 16, 1)
    expect(at(d.indices, 0)).toBeGreaterThanOrEqual(100 - 16 + 1)
    expect(at(d.indices, 0)).toBeLessThanOrEqual(103)
    expect(at(d.distances, 0)).toBe(Math.max(...Array.from(p.P).filter(Number.isFinite)))
  })

  it('discords are the largest finite values, greedily, each outside the zone of those taken (infinities and NaN skipped)', () => {
    const P = Array.from(toFlat(uniform(key(61), [90])), (v) => Math.round(v * 20) / 4)
    P[3] = Number.POSITIVE_INFINITY
    P[50] = Number.NaN
    const m = 12
    const zone = Math.ceil(m / 4)
    const order = P.map((v, i) => ({ v, i }))
      .filter((c) => Number.isFinite(c.v))
      .sort((x, y) => y.v - x.v || x.i - y.i)
    const want: { v: number; i: number }[] = []
    for (const c of order) if (want.length < 8 && want.every((w) => Math.abs(w.i - c.i) > zone)) want.push(c)
    const got = discords(P, m, 8)
    expect(got.indices).toEqual(want.map((w) => w.i))
    expect(got.distances).toEqual(want.map((w) => w.v))
    expect(discords([0.1, 0.2, 3, 0.1, 0.3, 0.2, 2, 0.1], 4, 2).indices).toEqual([2, 6])
    expect(discords([], 4, 3)).toEqual({ indices: [], distances: [] })
  })
})

describe('mass with the statistics of the series given once', () => {
  it('gives the distances it gives without them, and refuses statistics of another window or series', () => {
    const t = Float64Array.from(FLAT)
    const stats = subsequenceStats(t, M)
    for (const start of [0, 17, 45, 90]) {
      const q = t.slice(start, start + M)
      expect(Array.from(mass(q, t, { stats })), `query at ${start}`).toEqual(Array.from(mass(q, t)))
    }
    expect(() => mass(t.slice(0, M + 1), t, { stats })).toThrow(/another window/)
    expect(() => mass(t.slice(0, M), t.slice(0, 80), { stats })).toThrow(/another window/)
  })
})
