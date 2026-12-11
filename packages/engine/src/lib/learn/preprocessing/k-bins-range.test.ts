import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { quantile } from '../../stats/index.ts'
import { concat, mul, sliceAxis, tensor, toFlat } from '../../tensor/index.ts'
import { kBinsDiscretizer } from './features.ts'

// 200 draws of two features of different scale, then two rows of gross outliers.
const body = mul(normal(key(1), [200, 2]), tensor([[1, 10]]))
const x = concat(
  [
    body,
    tensor([
      [50, -80],
      [60, -70],
    ]),
  ],
  0,
)
const column = (j: number): number[] => toFlat(sliceAxis(x, 1, j, j + 1))

describe('kBinsDiscretizer with a range', () => {
  it('bins between given bounds: edges lo + i width, codes by the written-out rule, decoded to bin centres', () => {
    const [lo, hi, bins] = [-4, 6, 5]
    const fitted = kBinsDiscretizer({ nBins: bins, strategy: 'uniform', range: [lo, hi] }).fit({ x })
    const edges = fitted.params.edges
    expect(edges.length).toBe(2)
    for (const e of edges)
      for (let i = 0; i <= bins; i++)
        expect(Math.abs((e[i] as number) - (lo + (i * (hi - lo)) / bins))).toBeLessThan(1e-12)
    const probe = [-30, -4, -3.9, -2.01, -1.99, 0, 1.99, 2, 5.99, 6, 40]
    const codes = toFlat(fitted.transform(tensor(probe.map((v) => [v, v]))))
    probe.forEach((v, i) => {
      const want = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / ((hi - lo) / bins))))
      expect(codes[2 * i], `${v}`).toBe(want)
      expect(codes[2 * i + 1]).toBe(want)
    })
    const centres = toFlat(
      fitted.inverseTransform(
        tensor([
          [0, 0],
          [2, 4],
          [4, 4],
        ]),
      ),
    )
    expect(centres.map((c) => Math.round(c * 1e9) / 1e9)).toEqual([-3, -3, 1, 5, 5, 5])
  })

  it('is the default uniform binning when the range is the data minimum and maximum', () => {
    const plain = kBinsDiscretizer({ nBins: 6, strategy: 'uniform' }).fit({ x })
    const bounds = kBinsDiscretizer({ nBins: 6, strategy: 'uniform', range: [-80, 60] }).fit({ x })
    // The first feature spans [-2.6, 60] and the second [-80, 24] in the data, so only a shared range differs.
    expect(plain.params.edges[0]?.length).toBe(7)
    expect(bounds.params.edges[0]?.[0]).toBe(-80)
    expect(bounds.params.edges[1]?.[6]).toBe(60)
    const minmax = kBinsDiscretizer({
      nBins: 6,
      strategy: 'uniform',
      range: [Math.min(...column(0)), Math.max(...column(0))],
    }).fit({ x })
    expect(minmax.params.edges[0]).toEqual(plain.params.edges[0])
  })

  it("takes each feature's own quantiles, so outliers do not stretch the bins, and clips them to the edge bins", () => {
    const quantiles = [0.01, 0.99] as const
    const fitted = kBinsDiscretizer({
      nBins: 8,
      strategy: 'uniform',
      quantileMethod: 'linear',
      range: { quantiles },
    }).fit({ x })
    for (const j of [0, 1]) {
      const [lo, hi] = toFlat(quantile(column(j), tensor([...quantiles]), { method: 'linear' }))
      const e = fitted.params.edges[j] as number[]
      expect(Math.abs((e[0] as number) - (lo as number))).toBeLessThan(1e-12)
      expect(Math.abs((e[8] as number) - (hi as number))).toBeLessThan(1e-12)
    }
    const minmax = kBinsDiscretizer({ nBins: 8, strategy: 'uniform' }).fit({ x })
    const width = (e: number[] | undefined): number => ((e?.[8] as number) - (e?.[0] as number)) / 8
    expect(width(fitted.params.edges[0])).toBeLessThan(width(minmax.params.edges[0]) / 5)
    // The gross outliers sit in the last (first) bin of their feature and decode to its centre.
    const codes = toFlat(
      fitted.transform(
        tensor([
          [50, -80],
          [60, -70],
        ]),
      ),
    )
    expect(codes).toEqual([7, 0, 7, 0])
    const back = toFlat(fitted.inverseTransform(tensor([[7, 0]])))
    expect(back[0]).toBeLessThan(hiOf(fitted.params.edges[0]))
    expect(back[1]).toBeGreaterThan(loOf(fitted.params.edges[1]))
  })

  it('keeps nBins bins for a constant column when a range is given, and throws outside the bins with clip false', () => {
    const constant = kBinsDiscretizer({ nBins: 4, strategy: 'uniform', range: [0, 4] }).fit({
      x: tensor([[2], [2], [2]]),
    })
    expect(constant.params.edges[0]).toEqual([0, 1, 2, 3, 4])
    const strict = kBinsDiscretizer({ nBins: 4, strategy: 'uniform', range: [0, 4], clip: false }).fit({
      x: tensor([[1], [2]]),
    })
    expect(toFlat(strict.transform(tensor([[0], [4], [2.5]])))).toEqual([0, 3, 2])
    expect(() => strict.transform(tensor([[4.5]]))).toThrow(/4.5 is outside the bins \[0, 4\]/)
    expect(() => strict.transform(tensor([[-0.1]]))).toThrow(/outside the bins/)
    const clipping = kBinsDiscretizer({ nBins: 4, strategy: 'uniform', range: [0, 4] }).fit({ x: tensor([[1], [2]]) })
    expect(toFlat(clipping.transform(tensor([[-9], [9]])))).toEqual([0, 3])
  })

  it('refuses a range it cannot use', () => {
    expect(() => kBinsDiscretizer({ strategy: 'quantile', range: [0, 1] }).fit({ x })).toThrow(/'uniform' strategy/)
    expect(() => kBinsDiscretizer({ strategy: 'uniform', range: [2, 2] }).fit({ x })).toThrow(/low < high/)
    expect(() => kBinsDiscretizer({ strategy: 'uniform', range: { quantiles: [0.9, 0.1] } }).fit({ x })).toThrow(
      /0 <= low < high <= 1/,
    )
  })
})

const loOf = (e: number[] | undefined): number => e?.[0] as number
const hiOf = (e: number[] | undefined): number => e?.[e.length - 1] as number
