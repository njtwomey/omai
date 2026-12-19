import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { plotSpec } from './plot.ts'
import { lineMark } from './spec.ts'

describe('plotSpec', () => {
  it('turns a builder axis into a position scale', () => {
    const spec = plotSpec([lineMark({ y: [1, 2] })], {
      x: { scale: 'category', label: 'class', ticks: { rotate: 30 } },
      y: { label: 'y', limits: { kind: 'expand' }, inverse: true, splitLine: false, ticks: { interval: 0.5 } },
      previous: { y: [0, 5] },
    })
    expect(spec.scales['x']).toEqual({ kind: 'band', label: 'class', ticks: { rotate: 30 } })
    expect(spec.scales['y']).toMatchObject({
      kind: 'linear',
      reverse: true,
      grid: false,
      ticks: { step: 0.5 },
      include: [0, 5],
    })
  })

  it('shows the legend for more than one key unless told, and adds a secondary scale for secondary marks', () => {
    const one = plotSpec([lineMark({ y: [1], key: 'a' })])
    const two = plotSpec([lineMark({ y: [1], key: 'a' }), lineMark({ y: [1], key: 'b', secondary: true })])
    expect([one.legend, two.legend]).toEqual([false, true])
    expect(two.scales['y2']).toEqual({ kind: 'linear' })
    expect(plotSpec([], { legend: true }).legend).toBe(true)
  })

  it('draws in the options mode on the given figure', () => {
    const spec = plotSpec([], { figure: figure({ width: 300, height: 200 }), mode: 'dark', title: 't' })
    expect([spec.figure.width, spec.figure.mode, spec.title]).toEqual([300, 'dark', 't'])
  })
})
