import { describe, expect, it } from 'vitest'
import { fitRange } from '../figure/limits.ts'
import { columns } from './bars.ts'
import { segments } from './lines.ts'
import { cartesian } from './plot.ts'

describe('columns', () => {
  it('places bars by position, base and width, leaving out what is not finite', () => {
    const l = columns([
      { x: [0, 2, 4], height: [1, -2, Number.NaN] },
      { x: [1], height: [1], base: 5, width: 1, name: 'b' },
    ])
    expect((l.series[0] as { data: unknown }).data).toEqual([
      [-0.8, 0.8, 0, 1],
      [1.2, 2.8, 0, -2],
    ])
    expect(l.extent).toEqual({ x: [-0.8, 2.8], y: [-2, 6], baseline: 'y' })
    expect(columns([{ x: [1, 2], height: [3, 4] }], { horizontal: true }).extent.baseline).toBe('x')
    expect(() => columns([{ x: [1], height: [1, 2] }])).toThrow(/same length/)
    expect(cartesian([l]).series).toHaveLength(2)
  })
})

describe('segments', () => {
  it('draws one broken curve', () => {
    const l = segments([
      { from: [0, 0], to: [1, 1] },
      { from: [2, 0], to: [3, 1] },
    ])
    expect((l.series[0] as { data: unknown }).data).toEqual([
      [0, 0],
      [1, 1],
      [1, null],
      [2, 0],
      [3, 1],
      [3, null],
    ])
  })
})

describe('fitRange', () => {
  it('falls back when nothing is finite', () => {
    expect(fitRange([Number.NaN], [0, 10], 0)).toEqual([0, 10])
  })
})
