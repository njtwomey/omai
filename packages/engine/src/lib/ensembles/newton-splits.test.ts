import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { friedman1 } from '../datasets/index.ts'
import { matrixView } from '../estimator/index.ts'
import { keyFromPath } from '../random/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import { type SplitProblem, searchSplits } from '../trees/index.ts'
import { rawOf } from './_boosting.ts'
import { binFeatures } from './histogram-boosting.ts'
import { gradientBoostingRegressor, gradientHistogram, histGradientBoostingRegressor } from './index.ts'
import {
  histogramSplits,
  lossDerivatives,
  newtonGain,
  newtonLeaf,
  newtonSplitScan,
  type SecondOrderLoss,
  subtractHistogram,
} from './newton-splits.ts'

/** Rows of a Friedman problem: n rows of ten uniform features, and the targets. */
function friedman(n: number): { x: number[][]; y: number[] } {
  const data = generate(friedman1, { knobs: { n, noise: 1 }, key: keyFromPath(5, 0) }).data
  const d = data.x.shape[1] ?? 10
  const flat = toFlat(data.x)
  return {
    x: Array.from({ length: n }, (_, i) => Array.from(flat.slice(i * d, (i + 1) * d))),
    y: Array.from(toFlat(data.y)),
  }
}

/** The gain of splitting the rows with `keep` on the left, written out from the definition. */
function gainOf(g: number[], h: number[], keep: boolean[], lambda: number, gamma: number): number {
  let [GL, HL, G, H] = [0, 0, 0, 0]
  g.forEach((gi, i) => {
    G += gi
    H += h[i] ?? 0
    if (keep[i]) {
      GL += gi
      HL += h[i] ?? 0
    }
  })
  const [GR, HR] = [G - GL, H - HL]
  return 0.5 * (GL ** 2 / (HL + lambda) + GR ** 2 / (HR + lambda) - G ** 2 / (H + lambda)) - gamma
}

const column = (rows: number[][], j: number): number[] => rows.map((r) => r[j] ?? 0)

describe('newtonSplitScan', () => {
  const x = [3, 1, 2, 2, 5, 1, 4, 4, 4, 0]
  const g = [0.5, -1.2, 0.3, 2.0, -0.7, 1.1, -0.4, 0.9, -2.2, 0.6]
  const h = [1, 0.5, 2, 1.5, 1, 0.8, 1.2, 0.6, 1, 0.9]

  it('puts a threshold between each pair of distinct values and takes the gain from the definition', () => {
    const scan = newtonSplitScan(x, g, h, { lambda: 0.7, gamma: 0.2 })
    expect(Array.from(toFlat(scan.thresholds))).toEqual([0.5, 1.5, 2.5, 3.5, 4.5])
    toFlat(scan.thresholds).forEach((t, k) => {
      const keep = x.map((v) => v <= t)
      expect(toFlat(scan.gain)[k]).toBeCloseTo(gainOf(g, h, keep, 0.7, 0.2), 12)
      const GL = g.reduce((a, gi, i) => a + (keep[i] ? gi : 0), 0)
      const HR = h.reduce((a, hi, i) => a + (keep[i] ? 0 : hi), 0)
      expect(toFlat(scan.left.G)[k]).toBeCloseTo(GL, 12)
      expect(toFlat(scan.right.H)[k]).toBeCloseTo(HR, 12)
    })
    const gains = Array.from(toFlat(scan.gain))
    expect(scan.best?.gain).toBe(Math.max(...gains))
    expect(scan.best?.threshold).toBe(toFlat(scan.thresholds)[gains.indexOf(Math.max(...gains))])
  })

  it('shrinks the gain with lambda, subtracts gamma, and is NaN where a side is too light', () => {
    const xs = [1, 2, 3, 4]
    const gs = [-1, -1, 1, 1]
    const hs = [1, 1, 1, 1]
    const free = newtonSplitScan(xs, gs, hs, { lambda: 0 })
    expect(Array.from(toFlat(free.gain)).map((v) => Number(v.toFixed(10)))).toEqual([0.6666666667, 2, 0.6666666667])
    // lambda 1: 1/2 (1/2 + 1/4) = 0.375 beside the middle's 1/2 (4/3 + 4/3) = 4/3; gamma 0.5 comes off each.
    const penalised = newtonSplitScan(xs, gs, hs, { lambda: 1, gamma: 0.5 })
    expect(Array.from(toFlat(penalised.gain))[0]).toBeCloseTo(0.375 - 0.5, 12)
    expect(Array.from(toFlat(penalised.gain))[1]).toBeCloseTo(4 / 3 - 0.5, 12)
    const heavy = newtonSplitScan(xs, gs, hs, { lambda: 1, minChildWeight: 2 })
    const heavyGain = Array.from(toFlat(heavy.gain))
    expect(heavyGain.map(Number.isNaN)).toEqual([true, false, true])
    expect(heavy.best?.threshold).toBe(2.5)
    // No side can reach a Hessian sum of 3 on both sides of four rows of weight 1.
    const none = newtonSplitScan(xs, gs, hs, { minChildWeight: 3 })
    expect(none.best).toBeUndefined()
    // One value: no threshold at all.
    const flat = newtonSplitScan([2, 2, 2], [1, 2, 3], [1, 1, 1])
    expect(toFlat(flat.thresholds).length).toBe(0)
    expect(flat.best).toBeUndefined()
  })

  it('refuses a NaN, vectors of different lengths and negative penalties', () => {
    expect(() => newtonSplitScan([1, Number.NaN], [1, 1], [1, 1])).toThrow(/NaN/)
    expect(() => newtonSplitScan([1, 2, 3], [1, 1], [1, 1, 1])).toThrow(/one length/)
    expect(() => newtonSplitScan([1, 2], [1, 1], [1, 1], { lambda: -1 })).toThrow(/lambda/)
    expect(() => newtonSplitScan([1, 2], [1, 1], [1, 1], { minChildWeight: -1 })).toThrow(/minChildWeight/)
  })

  it('with the squared loss and no penalty is half the variance reduction the CART search computes', () => {
    const { x: rows, y } = friedman(100)
    const n = y.length
    const mean = y.reduce((a, b) => a + b, 0) / n
    const gs = y.map((v) => mean - v)
    const hs = y.map(() => 1)
    const problem: SplitProblem = {
      x: matrixView(rows, 'demo'),
      y: Float64Array.from(y),
      w: Float64Array.from(y, () => 1),
      k: 0,
      criterion: 'squared_error',
      minSamplesLeaf: 1,
      minWeightLeaf: 0,
      totalWeight: n,
    }
    const cart = searchSplits(
      problem,
      Int32Array.from(y, (_, i) => i),
      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
      { splitter: 'best' },
    )
    const scans = Array.from({ length: 10 }, (_, j) => newtonSplitScan(column(rows, j), gs, hs, { lambda: 0 }))
    const gains = scans.map((s) => s.best?.gain ?? Number.NEGATIVE_INFINITY)
    const feature = gains.indexOf(Math.max(...gains))
    expect(feature).toBe(cart.best?.feature)
    expect(scans[feature]?.best?.threshold).toBeCloseTo(cart.best?.threshold ?? Number.NaN, 12)
    expect(gains[feature]).toBeCloseTo(0.5 * n * (cart.best?.decrease ?? Number.NaN), 9)
  })
})

describe('lossDerivatives', () => {
  /** The derivative of a function of one raw value by central differences. */
  const slope = (f: (v: number) => number, v: number): number => (f(v + 1e-5) - f(v - 1e-5)) / 2e-5
  const second = (f: (v: number) => number, v: number): number => (f(v + 1e-4) - 2 * f(v) + f(v - 1e-4)) / 1e-8

  it('is the gradient and Hessian of the squared, Poisson, logistic and exponential losses as written out', () => {
    const losses: Record<string, (y: number, f: number) => number> = {
      squared_error: (y, f) => 0.5 * (y - f) ** 2,
      poisson: (y, f) => Math.exp(f) - y * f,
      log_loss: (y, f) => Math.log(1 + Math.exp(f)) - y * f,
      exponential: (y, f) => Math.exp(-(2 * y - 1) * f),
    }
    const ys: Record<string, number[]> = {
      squared_error: [0.3, -1.2, 2],
      poisson: [0, 3, 1],
      log_loss: [0, 1, 1],
      exponential: [1, 0, 1],
    }
    const raw = [0.4, -0.7, 1.1]
    for (const [name, loss] of Object.entries(losses)) {
      const y = ys[name] ?? []
      const { g, h } = lossDerivatives(name as SecondOrderLoss, y, raw)
      raw.forEach((f, i) => {
        expect(toFlat(g)[i]).toBeCloseTo(
          slope((v) => loss(y[i] ?? 0, v), f),
          6,
        )
        expect(toFlat(h)[i]).toBeCloseTo(
          second((v) => loss(y[i] ?? 0, v), f),
          4,
        )
      })
    }
  })

  it('gives the softmax cross-entropy derivative of one class, scaled by the row weights', () => {
    const raw = [
      [0.2, -0.1, 0.5],
      [1.0, 0.0, -1.0],
    ]
    const y = [2, 0]
    const loss = (row: number[], label: number): number => {
      const total = row.reduce((a, v) => a + Math.exp(v), 0)
      return -(row[label] ?? 0) + Math.log(total)
    }
    for (let c = 0; c < 3; c++) {
      const { g, h } = lossDerivatives('log_loss', y, raw, { classes: 3, output: c, sampleWeight: [2, 0.5] })
      raw.forEach((row, i) => {
        const at = (v: number): number =>
          loss(
            row.map((r, k) => (k === c ? v : r)),
            y[i] ?? 0,
          )
        const w = i === 0 ? 2 : 0.5
        expect(toFlat(g)[i]).toBeCloseTo(w * slope(at, row[c] ?? 0), 6)
        expect(toFlat(h)[i]).toBeCloseTo(
          w *
            (Math.exp(row[c] ?? 0) / row.reduce((a, v) => a + Math.exp(v), 0)) *
            (1 - Math.exp(row[c] ?? 0) / row.reduce((a, v) => a + Math.exp(v), 0)),
          12,
        )
      })
    }
  })

  it('refuses a loss with no Hessian, a wrong raw length, a class code out of range and a bad output', () => {
    expect(() => lossDerivatives('absolute_error' as unknown as SecondOrderLoss, [1], [0])).toThrow(/no Hessian/)
    expect(() => lossDerivatives('squared_error', [1, 2], [0])).toThrow(/raw must have 2/)
    expect(() => lossDerivatives('log_loss', [0, 2], [0, 0])).toThrow(/class codes/)
    expect(() => lossDerivatives('log_loss', [0, 1], [0, 0], { output: 1 })).toThrow(/output/)
    expect(() => lossDerivatives('squared_error', [1, 2], [0, 0], { sampleWeight: [1] })).toThrow(/sampleWeight/)
  })
})

describe('gradientHistogram', () => {
  const { x: rows, y } = friedman(100)
  // Feature 1 gets missing values on every ninth row.
  const withNaN = rows.map((r, i) => r.slice(0, 3).map((v, j) => (j === 1 && i % 9 === 0 ? Number.NaN : v)))
  const binning = binFeatures(matrixView(withNaN, 'demo', { allowNaN: true }), 6)
  const g = y.map((v, i) => v - 14 + (i % 3))
  const h = y.map((v) => 0.5 + (v % 1))

  /** The sums of a bin written out from the codes. */
  const sums = (j: number, b: number, chosen: number[]): { G: number; H: number; n: number } => {
    let [G, H, n] = [0, 0, 0]
    for (const r of chosen)
      if (binning.codes[r * 3 + j] === b) {
        G += g[r] ?? 0
        H += h[r] ?? 0
        n++
      }
    return { G, H, n }
  }
  const all = Array.from({ length: 100 }, (_, i) => i)

  it('adds each row to its bin, the missing values to the last', () => {
    const hist = gradientHistogram(binning, g, h)
    expect(hist.G.length).toBe(3)
    for (let j = 0; j < 3; j++) {
      const bins = hist.G[j]?.shape[0] ?? 0
      expect(bins).toBe((binning.edges[j]?.length ?? 0) + 2)
      for (let b = 0; b < bins; b++) {
        const s = sums(j, b, all)
        expect(toFlat(hist.G[j] ?? tensor([]))[b]).toBeCloseTo(s.G, 10)
        expect(toFlat(hist.H[j] ?? tensor([]))[b]).toBeCloseTo(s.H, 10)
        expect(toFlat(hist.count[j] ?? tensor([]))[b]).toBe(s.n)
      }
    }
    // Rows 0, 9, ..., 99: twelve missing values of feature 1, in its last bin.
    const missing = toFlat(hist.count[1] ?? tensor([]))
    expect(missing.at(-1)).toBe(12)
    expect(toFlat(hist.count[0] ?? tensor([])).at(-1)).toBe(0)
  })

  it('counts only the chosen rows, and a sibling is the parent minus the child', () => {
    const left = all.filter((r) => (withNaN[r]?.[0] ?? 0) <= 0.5)
    const right = all.filter((r) => (withNaN[r]?.[0] ?? 0) > 0.5)
    const parent = gradientHistogram(binning, g, h)
    const small = gradientHistogram(binning, g, h, { rows: left })
    const sibling = subtractHistogram(parent, small)
    const direct = gradientHistogram(binning, g, h, { rows: right })
    for (let j = 0; j < 3; j++) {
      expect(toFlat(small.count[j] ?? tensor([])).reduce((a, b) => a + b, 0)).toBe(left.length)
      toFlat(direct.G[j] ?? tensor([])).forEach((v, b) => {
        expect(toFlat(sibling.G[j] ?? tensor([]))[b]).toBeCloseTo(v, 10)
        expect(toFlat(sibling.H[j] ?? tensor([]))[b]).toBeCloseTo(toFlat(direct.H[j] ?? tensor([]))[b] ?? 0, 10)
        expect(toFlat(sibling.count[j] ?? tensor([]))[b]).toBe(toFlat(direct.count[j] ?? tensor([]))[b])
      })
    }
  })

  it('refuses vectors of the wrong length, a row outside the data and histograms of different shapes', () => {
    expect(() => gradientHistogram(binning, g.slice(1), h)).toThrow(/one value per row/)
    expect(() => gradientHistogram(binning, g, h, { rows: [100] })).toThrow(/outside/)
    const other = gradientHistogram(binFeatures(matrixView(withNaN, 'demo', { allowNaN: true }), 4), g, h)
    expect(() => subtractHistogram(gradientHistogram(binning, g, h), other)).toThrow(/same features and bins/)
  })
})

describe('histogramSplits', () => {
  const { x: rows, y } = friedman(100)
  const n = y.length
  const counts = y.map((v) => Math.max(0, Math.round(v / 4)))
  // Poisson gradients and Hessians at a raw prediction that depends on the first feature, so the Hessians differ by row.
  const mean = counts.reduce((a, b) => a + b, 0) / n
  const { g, h } = lossDerivatives(
    'poisson',
    counts,
    rows.map((r) => Math.log(mean) + (r[0] ?? 0) - 0.5),
  )
  const gs = Array.from(toFlat(g))
  const hs = Array.from(toFlat(h))
  expect(new Set(hs).size).toBeGreaterThan(90)

  it('with a bin for every distinct value finds the best split of the exact scan, feature by feature', () => {
    const binning = binFeatures(matrixView(rows, 'demo'), 255)
    const splits = histogramSplits(gradientHistogram(binning, g, h), { lambda: 1 })
    expect(splits.length).toBe(10)
    splits.forEach((split, j) => {
      const exact = newtonSplitScan(column(rows, j), gs, hs, { lambda: 1 })
      expect(split.feature).toBe(j)
      expect(split.gain).toBeCloseTo(exact.best?.gain ?? Number.NaN, 9)
      expect(split.threshold).toBeCloseTo(exact.best?.threshold ?? Number.NaN, 12)
      expect(split.missingLeft).toBe(false)
    })
  })

  it('with few bins scores each boundary as the rows at or below its edge, and never beats the exact scan', () => {
    const binning = binFeatures(matrixView(rows, 'demo'), 8)
    const splits = histogramSplits(gradientHistogram(binning, g, h), { lambda: 0.5, gamma: 0.1 })
    splits.forEach((split) => {
      const j = split.feature
      const edges = binning.edges[j] ?? []
      const gains = toFlat(split.gains)
      expect(gains.length).toBe(edges.length)
      edges.forEach((edge, b) => {
        const keep = column(rows, j).map((v) => v <= edge)
        expect(gains[b]).toBeCloseTo(gainOf(gs, hs, keep, 0.5, 0.1), 9)
      })
      expect(split.gain).toBe(Math.max(...gains))
      expect(split.threshold).toBe(edges[split.bin])
      const exact = newtonSplitScan(column(rows, j), gs, hs, { lambda: 0.5, gamma: 0.1 })
      expect(split.gain).toBeLessThanOrEqual((exact.best?.gain ?? 0) + 1e-9)
    })
  })

  it('sends the missing values the way that gains more and respects the smallest side', () => {
    const missingRows = rows.map((r, i) => r.slice(0, 2).map((v, j) => (j === 0 && i % 5 === 0 ? Number.NaN : v)))
    const binning = binFeatures(matrixView(missingRows, 'demo', { allowNaN: true }), 10)
    const minLeaf = 10
    const splits = histogramSplits(gradientHistogram(binning, g, h), { lambda: 1, minSamplesLeaf: minLeaf })
    const split = splits.find((s) => s.feature === 0)
    expect(split).toBeDefined()
    const edges = binning.edges[0] ?? []
    const x0 = column(missingRows, 0)
    // Each boundary with the missing rows on each side, written out.
    const gainsAt = (edge: number, missingLeft: boolean): number => {
      const keep = x0.map((v) => (Number.isNaN(v) ? missingLeft : v <= edge))
      const left = keep.filter(Boolean).length
      return left < minLeaf || n - left < minLeaf ? Number.NaN : gainOf(gs, hs, keep, 1, 0)
    }
    edges.forEach((edge, b) => {
      const [toLeft, toRight] = [gainsAt(edge, true), gainsAt(edge, false)]
      const best = Number.isNaN(toLeft) ? toRight : Number.isNaN(toRight) ? toLeft : Math.max(toLeft, toRight)
      const got = toFlat(split?.gains ?? tensor([]))[b] ?? Number.NaN
      if (Number.isNaN(best)) expect(Number.isNaN(got)).toBe(true)
      else expect(got).toBeCloseTo(best, 9)
    })
    const bin = split?.bin ?? 0
    expect(split?.missingLeft).toBe(gainsAt(edges[bin] ?? 0, true) > gainsAt(edges[bin] ?? 0, false))
    // A boundary leaving fewer than ten rows on a side is not chosen.
    const small = histogramSplits(gradientHistogram(binning, g, h), { minSamplesLeaf: 60 })
    expect(small.length).toBeLessThan(2)
  })

  it('picks the root split of histogram gradient boosting, the same feature and the same edge', () => {
    const mean0 = y.reduce((a, b) => a + b, 0) / n
    const binning = binFeatures(matrixView(rows, 'demo'), 255)
    const splits = histogramSplits(
      gradientHistogram(
        binning,
        y.map((v) => mean0 - v),
        y.map(() => 1),
      ),
      { lambda: 0, minSamplesLeaf: 1 },
    )
    const best = splits.reduce((a, b) => (b.gain > a.gain ? b : a))
    const fitted = histGradientBoostingRegressor({ nEstimators: 1, maxLeafNodes: 2, minSamplesLeaf: 1, l2: 0 }).fit(
      { x: rows, y },
      { key: keyFromPath(0, 1) },
    )
    const tree = fitted.params.stages[0]?.[0]
    expect(tree?.feature[0]).toBe(best.feature)
    expect(tree?.threshold[0]).toBeCloseTo(best.threshold, 12)
  })
})

describe('the Newton leaves of gradient boosting', () => {
  it('have the root split of the second-order scan and the leaf value -G / (H + lambda), at a stage with varying Hessians', () => {
    const { x: rows, y } = friedman(100)
    const counts = y.map((v) => Math.max(0, Math.round(v / 4)))
    const lambda = 2
    const fitted = gradientBoostingRegressor({
      nEstimators: 2,
      maxDepth: 1,
      loss: 'poisson',
      leaves: 'newton',
      l2: lambda,
      minSamplesLeaf: 1,
    }).fit({ x: rows, y: counts }, { key: keyFromPath(0, 4) })
    // The second tree is grown at the raw predictions of the first stage, where the Poisson Hessian exp(f) varies by row.
    const tree = fitted.params.stages[1]?.[0]
    const { g, h } = lossDerivatives('poisson', counts, rawOf(fitted.params, rows, 1).f)
    expect(new Set(toFlat(h)).size).toBe(2)
    // The tree grower splits on the unpenalised gain (a weighted variance reduction of g / h); the leaf values add lambda.
    const scans = Array.from({ length: 10 }, (_, j) => newtonSplitScan(column(rows, j), g, h, { lambda: 0 }))
    const gains = scans.map((s) => s.best?.gain ?? Number.NEGATIVE_INFINITY)
    const feature = gains.indexOf(Math.max(...gains))
    expect(tree?.feature[0]).toBe(feature)
    const best = scans[feature]
    expect(tree?.threshold[0]).toBeCloseTo(best?.best?.threshold ?? Number.NaN, 12)
    const k = toFlat(best?.thresholds ?? tensor([])).indexOf(best?.best?.threshold ?? Number.NaN)
    const [GL, HL] = [toFlat(best?.left.G ?? tensor([]))[k] ?? 0, toFlat(best?.left.H ?? tensor([]))[k] ?? 0]
    expect(tree?.value[1]?.[0]).toBeCloseTo(-GL / (HL + lambda), 12)
    const [GR, HR] = [toFlat(best?.right.G ?? tensor([]))[k] ?? 0, toFlat(best?.right.H ?? tensor([]))[k] ?? 0]
    expect(tree?.value[2]?.[0]).toBeCloseTo(-GR / (HR + lambda), 12)
  })
})

describe('one split from its side sums', () => {
  it('is the gain the scan reports at each threshold, and the leaf value that attains it', () => {
    const x = [1, 4, 2, 8, 5, 7]
    const g = [-1, 0.5, -0.8, 1.2, 0.1, 0.9]
    const h = [1, 0.5, 0.9, 0.4, 1.1, 0.7]
    const options = { lambda: 0.7, gamma: 0.2 }
    const scan = newtonSplitScan(x, g, h, options)
    const gains = toFlat(scan.gain)
    for (const [k, threshold] of toFlat(scan.thresholds).entries()) {
      const side = (left: boolean) => {
        const rows = x.map((_, i) => i).filter((i) => (x[i] ?? 0) <= threshold === left)
        return { G: rows.reduce((a, i) => a + (g[i] ?? 0), 0), H: rows.reduce((a, i) => a + (h[i] ?? 0), 0) }
      }
      expect(newtonGain({ left: side(true), right: side(false) }, options)).toBeCloseTo(gains[k] ?? Number.NaN, 12)
    }
    expect(newtonLeaf(-6, 2)).toBe(2)
    expect(newtonGain({ left: { G: 1, H: 0.1 }, right: { G: 1, H: 3 } }, { minChildWeight: 1 })).toBeNaN()
  })
})
