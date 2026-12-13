import { describe, expect, it } from 'vitest'
import { referenceLines } from './functions.ts'
import { lines } from './lines.ts'
import { cartesian, layer } from './plot.ts'
import { rug } from './points.ts'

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
