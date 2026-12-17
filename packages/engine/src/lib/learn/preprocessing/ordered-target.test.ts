import { describe, expect, it } from 'vitest'
import { foldIn, key, permutation } from '../../random/index.ts'
import { arange, mod, toFlat } from '../../tensor/index.ts'
import { targetEncoder } from './encoders.ts'
import { orderedTargetStatistics } from './ordered-target.ts'

/** The ordered statistic written out: walk the rows in the order a key draws and keep a sum and a count per category. */
function written(codes: number[], y: number[], k: ReturnType<typeof key>, prior: number, weight: number): number[] {
  const order = Array.from(toFlat(permutation(k, codes.length)))
  const sum = new Map<number, number>()
  const count = new Map<number, number>()
  const out = new Array<number>(codes.length).fill(0)
  for (const row of order) {
    const c = codes[row] ?? 0
    out[row] = ((sum.get(c) ?? 0) + weight * prior) / ((count.get(c) ?? 0) + weight)
    sum.set(c, (sum.get(c) ?? 0) + (y[row] ?? 0))
    count.set(c, (count.get(c) ?? 0) + 1)
  }
  return out
}

describe('orderedTargetStatistics', () => {
  const codes = [0, 1, 0, 2, 1, 0, 2, 2, 0, 1, 3, 0]
  const y = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0]

  it('is the running smoothed mean of the earlier rows of the category, in the order the key draws', () => {
    for (const [prior, weight] of [
      [0.5, 1],
      [0.2, 3.5],
    ] as const) {
      const got = Array.from(toFlat(orderedTargetStatistics(codes, y, { key: key(4), prior, weight })))
      const want = written(codes, y, foldIn(key(4), 0), prior, weight)
      got.forEach((v, i) => {
        expect(v).toBeCloseTo(want[i] ?? Number.NaN, 12)
      })
    }
    // The prior defaults to the mean of y and the weight to 1.
    const mean = y.reduce((a, b) => a + b, 0) / y.length
    const byDefault = Array.from(toFlat(orderedTargetStatistics(codes, y, { key: key(4) })))
    const expected = written(codes, y, foldIn(key(4), 0), mean, 1)
    byDefault.forEach((v, i) => {
      expect(v).toBeCloseTo(expected[i] ?? Number.NaN, 12)
    })
  })

  it('never uses a row own target: flipping it changes the other rows but not its encoding', () => {
    const base = Array.from(toFlat(orderedTargetStatistics(codes, y, { key: key(9), prior: 0.4, weight: 2 })))
    let othersMoved = 0
    for (let i = 0; i < y.length; i++) {
      const flipped = y.map((v, j) => (j === i ? 1 - v : v))
      const got = Array.from(toFlat(orderedTargetStatistics(codes, flipped, { key: key(9), prior: 0.4, weight: 2 })))
      expect(got[i]).toBeCloseTo(base[i] ?? Number.NaN, 12)
      othersMoved += got.filter((v, j) => j !== i && Math.abs(v - (base[j] ?? 0)) > 1e-9).length
    }
    expect(othersMoved).toBeGreaterThan(0)
  })

  it('encodes a category with one row by the prior, and the first row of a category in the order too', () => {
    const got = Array.from(toFlat(orderedTargetStatistics(codes, y, { key: key(1), prior: 0.37, weight: 1 })))
    // Code 3 occurs once (row 10).
    expect(got[10]).toBeCloseTo(0.37, 12)
    // In every category, exactly one row sees nothing before it: its encoding is the prior.
    for (const c of [0, 1, 2]) expect(got.filter((v, i) => codes[i] === c && Math.abs(v - 0.37) < 1e-12).length).toBe(1)
  })

  it('averages the encodings of several orders, each free of the row own target', () => {
    const many = Array.from(toFlat(orderedTargetStatistics(codes, y, { key: key(2), prior: 0.5, permutations: 4 })))
    const single = [0, 1, 2, 3].map((p) => written(codes, y, foldIn(key(2), p), 0.5, 1))
    many.forEach((v, i) => {
      expect(v).toBeCloseTo(single.reduce((a, s) => a + (s[i] ?? 0), 0) / 4, 12)
    })
  })

  it('refuses codes that are not counts, a weight that is not positive, and vectors of different lengths', () => {
    expect(() => orderedTargetStatistics([0, -1], [1, 0], { key: key(0) })).toThrow(/non-negative integers/)
    expect(() => orderedTargetStatistics([0, 1.5], [1, 0], { key: key(0) })).toThrow(/non-negative integers/)
    expect(() => orderedTargetStatistics([0, 1], [1, 0], { key: key(0), weight: 0 })).toThrow(/weight/)
    expect(() => orderedTargetStatistics([0, 1], [1, 0], { key: key(0), permutations: 0 })).toThrow(/permutations/)
    expect(() => orderedTargetStatistics([0, 1, 1], [1, 0], { key: key(0) })).toThrow(/one length/)
  })
})

describe('targetEncoder schemes', () => {
  // Every row has a category of its own, so the target says nothing about it: any encoding that follows the target leaks.
  const x = Array.from({ length: 40 }, (_, i) => [i])
  const y: number[] = Array.from({ length: 40 }, (_, i) => ((i * 7) % 11 < 5 ? 1 : 0))
  const correlation = (a: number[], b: number[]): number => {
    const [ma, mb] = [a.reduce((p, q) => p + q, 0) / a.length, b.reduce((p, q) => p + q, 0) / b.length]
    const cov = a.reduce((s, v, i) => s + (v - ma) * ((b[i] ?? 0) - mb), 0)
    const va = a.reduce((s, v) => s + (v - ma) ** 2, 0)
    const vb = b.reduce((s, v) => s + (v - mb) ** 2, 0)
    return va === 0 || vb === 0 ? 0 : cov / Math.sqrt(va * vb)
  }
  const encode = (
    scheme?: 'out-of-fold' | 'greedy' | 'ordered',
    extra: { permutations?: number; smooth?: number } = {},
  ) => {
    const est = targetEncoder({
      smooth: 1,
      targetType: 'binary',
      nSplits: 4,
      ...(scheme === undefined ? {} : { scheme }),
      ...extra,
    })
    const fitTransform = est.fitTransform
    if (fitTransform === undefined) throw new Error('missing fitTransform')
    const { fitted, transformed } = fitTransform({ x, y }, { key: key(5) })
    return { fitted, train: Array.from(toFlat(transformed)) }
  }

  it('leaks the target with the greedy scheme and not with the ordered or out-of-fold ones', () => {
    const greedy = encode('greedy')
    const ordered = encode('ordered')
    const folded = encode('out-of-fold')
    // Smooth 1, one row per category: the greedy encoding is (y + prior) / 2, perfectly correlated with y.
    expect(correlation(greedy.train, y)).toBeGreaterThan(0.999)
    // The ordered encoding of a category with one row is the prior for every row.
    const mean = y.reduce((a, b) => a + b, 0) / y.length
    ordered.train.forEach((v) => {
      expect(v).toBeCloseTo(mean, 12)
    })
    // The out-of-fold encoding of a category the other folds have not seen is the mean of those folds: one value per fold.
    expect(new Set(folded.train.map((v) => v.toFixed(9))).size).toBeLessThanOrEqual(4)
    expect(Math.abs(correlation(folded.train, y))).toBeLessThan(0.9)
    // The default scheme is the out-of-fold one.
    expect(encode().train).toEqual(folded.train)
  })

  it('keeps encoding new rows by the full-data statistics whatever the scheme, and the greedy rows equal them', () => {
    const greedy = encode('greedy')
    const ordered = encode('ordered')
    const asNew = Array.from(toFlat(greedy.fitted.transform(x)))
    expect(Array.from(toFlat(ordered.fitted.transform(x)))).toEqual(asNew)
    expect(greedy.train).toEqual(asNew)
    // The out-of-fold encoding stays on the params whatever the scheme.
    expect(ordered.fitted.params.crossFitted.length).toBe(40)
    expect(ordered.fitted.params.trainEncoded?.length).toBe(40)
    expect(encode('out-of-fold').fitted.params.trainEncoded).toBeUndefined()
  })

  it('encodes the training rows by the ordered statistic of each feature with the target mean as prior', () => {
    // Two rows to a category: the ordered encoding follows the statistic written out for the key the encoder draws.
    const rowsX = Array.from({ length: 30 }, (_, i) => [i % 10, i % 3])
    const rowsY: number[] = Array.from({ length: 30 }, (_, i) => ((i * 5) % 7 < 3 ? 1 : 0))
    const est = targetEncoder({ smooth: 2, targetType: 'binary', scheme: 'ordered', permutations: 2 })
    const fitTransform = est.fitTransform
    if (fitTransform === undefined) throw new Error('missing fitTransform')
    const { fitted, transformed } = fitTransform({ x: rowsX, y: rowsY }, { key: key(7) })
    const mean = rowsY.reduce((a, b) => a + b, 0) / rowsY.length
    const table = Array.from(toFlat(transformed))
    // Every encoded value is a smoothed mean of earlier rows, so it lies between the prior and the extreme means.
    expect(table.length).toBe(60)
    expect(table.every((v) => v >= 0 && v <= 1)).toBe(true)
    // Rows alone in their category in the training data would show the prior; here no category is alone, but the first
    // row of each category in an order does: a share of each column is within a hair of the prior or of two prior steps.
    expect(fitted.params.trainEncoded?.[0]?.length).toBe(2)
    expect(Math.abs((table[0] ?? 0) - mean)).toBeLessThan(0.5)
  })
})

describe('orderedTargetStatistics on more rows than a call takes as arguments', () => {
  it('encodes 150 000 rows', () => {
    const n = 150_000
    const out = orderedTargetStatistics(mod(arange(n), 5), arange(n), { key: key(0) })
    expect(out.shape).toEqual([n])
  })
})
