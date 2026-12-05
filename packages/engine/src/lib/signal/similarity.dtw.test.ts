// Dynamic time warping: the table fill compares three costs held in locals over the band's columns only. Whatever the fill, the table is the
// recurrence of the step pattern (written here with a map of cells, apart from the fill), the warping path starts and ends at the corners
// with the steps of the pattern and costs what the distance says, the distance of `dtwDistance` is the one of `dtw`, and a window that
// leaves no alignment fails. Integer-valued series make many equal costs (the tie rule), and the last cases hold NaN, infinite samples
// and odd windows.
import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type DtwOptions, dtw, dtwAlgorithm, dtwDistance, type StepPattern } from './similarity.ts'

/** A result as text with the sign of a zero and the non-finite numbers kept. */
function text(v: unknown): string {
  return JSON.stringify(v, (_, x: unknown) =>
    typeof x === 'number' && (!Number.isFinite(x) || Object.is(x, -0)) ? `#${x}` : x,
  )
}

const levels = (seed: number, n: number): number[] =>
  Array.from(toFlat(uniform(key(seed), [n])), (v) => Math.floor(v * 6))
const reals = (seed: number, n: number): number[] => Array.from(toFlat(normal(key(seed), [n])))
const vectors = (seed: number, n: number, d: number): number[][] => {
  const flat = toFlat(normal(key(seed), [n * d]))
  return Array.from({ length: n }, (_, i) => Array.from({ length: d }, (_, k) => flat[i * d + k] ?? 0))
}

const SERIES: Record<string, [unknown, unknown]> = {
  levels: [levels(1, 40), levels(2, 33)],
  reals: [reals(3, 41), reals(4, 37)],
  square: [reals(5, 30), reals(6, 30)],
  vectors: [vectors(7, 25, 3), vectors(8, 31, 3)],
  tall: [reals(9, 36), reals(10, 5)],
  wide: [reals(11, 4), reals(12, 29)],
  single: [[2], [2]],
  one: [[1.5], reals(13, 6)],
}
const PATTERNS = ['symmetric2', 'symmetric1', 'asymmetric'] as const
const WINDOWS: readonly (number | undefined)[] = [undefined, 0, 1, 4, 9.5, 100]

const asRows = (s: unknown): number[][] =>
  (s as unknown[]).map((v) => (Array.isArray(v) ? (v as number[]) : [v as number]))

function localCost(a: number[], b: number[], squared: boolean): number {
  let sum = 0
  for (const [k, v] of a.entries()) sum += (v - (b[k] as number)) ** 2
  return squared ? sum : Math.sqrt(sum)
}

/** The accumulated costs of the pattern's recurrence over a map of cells (Infinity where no step reaches), and the step into each cell. */
function reference(
  x: unknown,
  y: unknown,
  options: DtwOptions,
): { g: Map<string, number>; step: Map<string, number>; n: number; m: number } {
  const a = asRows(x)
  const b = asRows(y)
  const pattern: StepPattern = options.stepPattern ?? 'symmetric2'
  const squared = options.cost === 'squared'
  const window = options.window ?? Number.POSITIVE_INFINITY
  const reach = Number.isNaN(window) ? Number.POSITIVE_INFINITY : Math.floor(window)
  const g = new Map<string, number>()
  const step = new Map<string, number>()
  const at = (i: number, j: number): number =>
    i < 0 || j < 0 ? Number.POSITIVE_INFINITY : (g.get(`${i},${j}`) ?? Number.POSITIVE_INFINITY)
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      if (Math.abs(i - j) > reach) continue
      const d = localCost(a[i] as number[], b[j] as number[], squared)
      if (i === 0 && j === 0) {
        g.set('0,0', d)
        continue
      }
      // Candidates in the order of the tie rule: the first of equal costs wins.
      const candidates: [number, number][] =
        pattern === 'asymmetric'
          ? [
              [at(i - 1, j) + d, 2],
              [at(i - 1, j - 1) + d, 0],
              [at(i - 1, j - 2) + d, 3],
            ]
          : [
              [at(i - 1, j - 1) + (pattern === 'symmetric2' ? 2 : 1) * d, 0],
              [at(i, j - 1) + d, 1],
              [at(i - 1, j) + d, 2],
            ]
      let best = Number.POSITIVE_INFINITY
      let choice = -1
      for (const [cost, s] of candidates)
        if (cost < best) {
          best = cost
          choice = s
        }
      g.set(`${i},${j}`, best)
      step.set(`${i},${j}`, choice)
    }
  }
  return { g, step, n: a.length, m: b.length }
}

function sameCost(got: number, want: number, label: string): void {
  if (Number.isFinite(want)) expect(got, label).toBeCloseTo(want, 9)
  else expect(got, label).toBe(want)
}

describe('the table is the recurrence of the step pattern', () => {
  for (const [name, [x, y]] of Object.entries(SERIES)) {
    for (const stepPattern of PATTERNS) {
      for (const cost of ['euclidean', 'squared'] as const) {
        it(`${name} ${stepPattern} ${cost}: every cell, the steps taken, and the windows`, () => {
          const base: DtwOptions = { stepPattern, cost }
          const run = runAlgorithm(dtwAlgorithm(x as never, y as never, base), { maxSteps: 200 })
          const ref = reference(x, y, base)
          for (let i = 0; i < ref.n; i++)
            for (let j = 0; j < ref.m; j++) {
              const want = ref.g.get(`${i},${j}`) ?? Number.POSITIVE_INFINITY
              sameCost(run.state.g[i * ref.m + j] as number, want, `g[${i}][${j}]`)
              if (Number.isFinite(want) && (i > 0 || j > 0))
                expect(run.state.dir[i * ref.m + j], `step ${i},${j}`).toBe(ref.step.get(`${i},${j}`))
            }
          for (const window of WINDOWS) {
            const options: DtwOptions = window === undefined ? base : { ...base, window }
            const r = reference(x, y, options)
            const total = r.g.get(`${r.n - 1},${r.m - 1}`) ?? Number.POSITIVE_INFINITY
            if (!Number.isFinite(total)) {
              expect(() => dtw(x as never, y as never, options), `window ${window}`).toThrow(/no alignment/)
              continue
            }
            const result = dtw(x as never, y as never, options)
            const root = cost === 'squared'
            expect(result.distance, `window ${window}`).toBeCloseTo(root ? Math.sqrt(total) : total, 9)
            const norm =
              stepPattern === 'symmetric2'
                ? total / (r.n + r.m)
                : stepPattern === 'asymmetric'
                  ? total / r.n
                  : Number.NaN
            const want = root ? Math.sqrt(norm) : norm
            if (Number.isNaN(want)) expect(result.normalizedDistance).toBeNaN()
            else expect(result.normalizedDistance).toBeCloseTo(want, 9)
            checkPath(result.index1, result.index2, x, y, options, total)
          }
        })
      }
    }
  }
})

/** The path starts and ends at the corners, moves by the pattern's steps within the window, and costs the total. */
function checkPath(
  index1: number[],
  index2: number[],
  x: unknown,
  y: unknown,
  options: DtwOptions,
  total: number,
): void {
  const a = asRows(x)
  const b = asRows(y)
  const pattern = options.stepPattern ?? 'symmetric2'
  const squared = options.cost === 'squared'
  const window = options.window ?? Number.POSITIVE_INFINITY
  expect([index1[0], index2[0]]).toEqual([0, 0])
  expect([index1.at(-1), index2.at(-1)]).toEqual([a.length - 1, b.length - 1])
  let cost = localCost(a[0] as number[], b[0] as number[], squared)
  for (let k = 1; k < index1.length; k++) {
    const di = (index1[k] as number) - (index1[k - 1] as number)
    const dj = (index2[k] as number) - (index2[k - 1] as number)
    const allowed =
      pattern === 'asymmetric'
        ? [
            [1, 0],
            [1, 1],
            [1, 2],
          ]
        : [
            [1, 1],
            [0, 1],
            [1, 0],
          ]
    expect(
      allowed.some(([p, q]) => p === di && q === dj),
      `step ${di},${dj}`,
    ).toBe(true)
    expect(Math.abs((index1[k] as number) - (index2[k] as number))).toBeLessThanOrEqual(
      Number.isNaN(window) ? Infinity : Math.floor(window),
    )
    const d = localCost(a[index1[k] as number] as number[], b[index2[k] as number] as number[], squared)
    cost += pattern === 'symmetric2' && di === 1 && dj === 1 ? 2 * d : d
  }
  expect(cost).toBeCloseTo(total, 8)
}

describe('dtwDistance', () => {
  it('is the distance of dtw to the last bit for every pattern, cost, band and series, or fails as it does', () => {
    const outcome = (f: () => number): string => {
      try {
        return text(f())
      } catch (e) {
        return `error ${(e as Error).message}`
      }
    }
    for (const [name, [x, y]] of Object.entries(SERIES)) {
      for (const stepPattern of PATTERNS) {
        for (const cost of ['euclidean', 'squared'] as const) {
          for (const window of [...WINDOWS, Number.NaN, -1]) {
            const options: DtwOptions = window === undefined ? { stepPattern, cost } : { stepPattern, cost, window }
            const label = `${name} ${stepPattern} ${cost} ${window}`
            const full = outcome(() => dtw(x as never, y as never, options).distance)
            expect(
              outcome(() => dtwDistance(x as never, y as never, options)),
              label,
            ).toBe(full)
          }
        }
      }
    }
  })

  it('rejects series of different dimension', () => {
    expect(() => dtwDistance([[0, 1]], [0, 1])).toThrow(/dimension/)
  })
})

describe('odd data and windows', () => {
  const clean = reals(22, 15)
  const withNaN = reals(20, 18)
  withNaN[5] = Number.NaN
  const withInf = reals(21, 18)
  withInf[7] = Number.POSITIVE_INFINITY
  withInf[8] = Number.NEGATIVE_INFINITY

  it.each(PATTERNS)(
    '%s: a NaN window is no band, a negative window and an empty series leave no alignment',
    (stepPattern) => {
      const free = dtw(clean, reals(23, 15), { stepPattern })
      expect(dtw(clean, reals(23, 15), { stepPattern, window: Number.NaN })).toEqual(free)
      expect(dtw(clean, reals(23, 15), { stepPattern, window: Number.POSITIVE_INFINITY })).toEqual(free)
      expect(() => dtw(clean, reals(23, 15), { stepPattern, window: -1 })).toThrow(/no alignment/)
      expect(() => dtw(clean, reals(23, 15), { stepPattern, window: Number.NEGATIVE_INFINITY })).toThrow(/no alignment/)
      expect(() => dtw([], clean, { stepPattern })).toThrow()
      expect(() => dtw(clean, [], { stepPattern })).toThrow()
      // A window under one is the diagonal band: the fractional part is dropped, |i - j| being an integer.
      expect(dtw(clean, reals(23, 15), { stepPattern, window: 0.4 })).toEqual(
        dtw(clean, reals(23, 15), { stepPattern, window: 0 }),
      )
    },
  )

  it.each(PATTERNS)(
    '%s: a missing or infinite sample gives the same answer from the fill and from the distance alone',
    (stepPattern) => {
      for (const [x, y] of [
        [withNaN, clean],
        [clean, withNaN],
        [withInf, clean],
        [withInf, withInf],
      ]) {
        for (const window of [undefined, 3, 6]) {
          const options: DtwOptions = window === undefined ? { stepPattern } : { stepPattern, window }
          const fromFill = (): string => {
            try {
              return text(dtw(x as never, y as never, options).distance)
            } catch (e) {
              return `error ${(e as Error).message}`
            }
          }
          const alone = (): string => {
            try {
              return text(dtwDistance(x as never, y as never, options))
            } catch (e) {
              return `error ${(e as Error).message}`
            }
          }
          expect(alone()).toBe(fromFill())
        }
      }
    },
  )

  it('a run with a NaN sample finishes without hanging and stays one run per row', () => {
    const run = runAlgorithm(dtwAlgorithm(withNaN, clean), { maxSteps: 100 })
    expect(run.steps).toBeLessThanOrEqual(18)
  })
})
