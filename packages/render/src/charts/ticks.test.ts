import { describe, expect, it } from 'vitest'
import { gridSpec } from '../figure/grid.ts'
import { subplots } from './compose.ts'
import { referenceLines } from './functions.ts'
import { lines } from './lines.ts'
import { cartesian, layer, logRange } from './plot.ts'
import { points, rug } from './points.ts'

// biome-ignore lint/suspicious/noExplicitAny: tests inspect untyped ECharts option trees
type Opt = any
const opt = (o: unknown): Opt => o as Opt

const unit = lines([{ x: [1, 12], y: [0, 1] }])

describe('a step between ticks', () => {
  it('puts the ticks at multiples of the step inside the range, not at the low end plus multiples', () => {
    const o = opt(cartesian([unit], { x: { limits: [0.4, 12.6], ticks: { interval: 1 } } }))
    const at = Array.from({ length: 12 }, (_, i) => i + 1)
    expect(o.xAxis[0].axisTick.customValues).toEqual(at)
    expect(o.xAxis[0].axisLabel.customValues).toEqual(at)
    expect(o.xAxis[0].min).toBe(0.4)
  })

  it('leaves an axis without a step to ECharts', () => {
    const o = opt(cartesian([unit]))
    expect(o.xAxis[0].axisLabel.customValues).toBeUndefined()
  })
})

describe('the ends of a log axis', () => {
  const log = (limits: readonly [number, number]): Opt =>
    opt(cartesian([lines([{ x: [1, 2], y: [limits[0], limits[1]] }])], { y: { scale: 'log', limits } })).yAxis[0]
      .axisLabel

  it('hides an end that would collide with the decade beside it, and keeps decades and distant ends', () => {
    expect(log([1e6, 1.05e8]).showMaxLabel).toBe(false)
    expect(log([1e6, 1e8]).showMaxLabel).toBe(true)
    expect(log([1e6, 5e8]).showMaxLabel).toBe(true)
    expect(log([2, 5]).showMinLabel).toBe(true)
  })

  it('writes a whole number at an end in full', () => {
    const o = opt(cartesian([unit], { x: { scale: 'log', limits: [16, 65536] } }))
    expect(o.xAxis[0].axisLabel.formatter(65536)).toBe('65536')
  })
})

describe('reference lines and rugs', () => {
  it('keeps a line label inside the plot unless asked for the end', () => {
    const label = (position?: 'end'): string => {
      const options = position === undefined ? {} : { labelPosition: position }
      return opt(referenceLines({ y: [{ value: 1, label: 'best possible' }] }, options)).series[0].markLine.data[0]
        .label.position
    }
    expect(label()).toBe('insideEndTop')
    expect(label('end')).toBe('end')
  })

  it('gives a named rug its own colour for the legend', () => {
    const series = opt(layer([...rug([0.2], { name: 'data', colour: '#123456' }).series])).series[0]
    expect(series.color).toBe('#123456')
  })
})

describe('a log axis over data with non-positive values', () => {
  const yRange = (o: unknown, i = 0): [number, number] => {
    const axis = (o as { yAxis: { min: number; max: number }[] }).yAxis[i] as { min: number; max: number }
    return [axis.min, axis.max]
  }

  it('ranges over the positive values only', () => {
    const [lo, hi] = yRange(cartesian([lines([{ x: [0, 1, 2, 3], y: [0, -1, 10, 100] }])], { y: { scale: 'log' } }))
    expect(lo).toBeGreaterThanOrEqual(5)
    expect(lo).toBeLessThanOrEqual(10)
    expect(hi).toBeGreaterThanOrEqual(100)
    expect(hi).toBeLessThanOrEqual(200)
  })

  it('ranges points the same way, and a log x axis too', () => {
    const o = cartesian([points([{ x: [0, 1, 10], y: [0, 2, 20] }])], { x: { scale: 'log' }, y: { scale: 'log' } })
    const x = (o as { xAxis: { min: number; max: number }[] }).xAxis[0] as { min: number; max: number }
    expect(x.min).toBeGreaterThanOrEqual(0.5)
    expect(yRange(o)[0]).toBeGreaterThanOrEqual(1)
  })

  it('gives a positive default range when nothing is positive', () => {
    const [lo, hi] = yRange(cartesian([lines([{ y: [0, -1, -2] }])], { y: { scale: 'log' } }))
    expect(lo).toBeGreaterThan(0)
    expect(hi).toBeGreaterThan(lo)
  })

  it('shares a positive range across the panels of a grid', () => {
    const grid = gridSpec(1, 2, {
      cells: [
        { id: 'a', row: 0, col: 0 },
        { id: 'b', row: 0, col: 1, sharey: 'a' },
      ],
    })
    const o = subplots(grid, {
      a: { layers: [lines([{ y: [0, 1, 10] }])], options: { y: { scale: 'log' } } },
      b: { layers: [lines([{ y: [2, 100] }])], options: { y: { scale: 'log' } } },
    })
    const [lo, hi] = yRange(o)
    expect(lo).toBeGreaterThanOrEqual(0.5)
    expect(hi).toBeLessThan(201)
    expect(yRange(o, 1)).toEqual([lo, hi])
  })

  it('ignores a non-positive low end of an extent rather than clamping it', () => {
    expect(logRange({ kind: 'auto', pad: 0 }, [0, 100])[0]).toBeGreaterThan(1e-10)
  })
})
