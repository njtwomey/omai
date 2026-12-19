import { describe, expect, it } from 'vitest'
import { cellMark, histogramMark } from './derived.ts'

describe('histogramMark', () => {
  it('counts each value once, the last edge closed, and accumulates or normalises when asked', () => {
    const values = [0, 0.5, 1, 1.5, 2, 2, 3]
    const m = histogramMark(values, { bins: 3 })
    expect(m.y1).toEqual([2, 2, 3])
    expect(histogramMark(values, { bins: 3, cumulative: true }).y1).toEqual([2, 4, 7])
    const d = histogramMark(values, { bins: 3, density: true })
    const width = 1
    expect((d.y1 as number[]).reduce((a, b) => a + b * width, 0)).toBeCloseTo(1, 12)
  })

  it('lays the bins along y for a horizontal histogram', () => {
    const m = histogramMark([0, 1, 1], { bins: 2, horizontal: true })
    expect([m.y0, m.y1, m.x0, m.x1]).toEqual([
      [0, 0.5],
      [0.5, 1],
      [0, 0],
      [1, 2],
    ])
  })
})

describe('cellMark', () => {
  it('covers one band cell per value, rows on y, and leaves a missing value unwritten', () => {
    const m = cellMark(
      [
        [1, 2, 3],
        [4, 5, Number.NaN],
      ],
      { labels: (v) => v.toFixed(1) },
    )
    expect(m.x0).toEqual([-0.5, 0.5, 1.5, -0.5, 0.5, 1.5])
    expect(m.y0).toEqual([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5])
    expect(m.labels).toEqual(['1.0', '2.0', '3.0', '4.0', '5.0', ''])
    expect(cellMark([[1]], { labels: false }).labels).toBeUndefined()
  })
})
