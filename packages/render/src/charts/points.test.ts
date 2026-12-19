import { describe, expect, it } from 'vitest'
import { scatterChart } from './points.ts'

type Option = { legend: { data: { name: string }[] }; series: { type: string; name?: string; symbol?: string }[] }

describe('scatterChart', () => {
  it('draws through the figure spec: a series and a legend entry per group, in group order', () => {
    const o = scatterChart([
      { x: [0, 1, 2], y: [0, 1, 0], groups: [1, 0, 1], groupNames: { 0: 'a', 1: 'b' } },
    ]) as unknown as Option
    expect(o.legend.data.map((d) => d.name)).toEqual(['a', 'b'])
    expect(o.series.filter((s) => s.type === 'scatter').map((s) => s.name)).toEqual(['a', 'b'])
  })

  it('writes labels as text and keeps the layer path for markers the spec does not draw', () => {
    const labelled = scatterChart([{ x: [0, 1], y: [0, 1], labels: ['p', 'q'] }]) as unknown as Option
    expect(labelled.series.some((s) => s.type === 'custom')).toBe(true)
    const planes = scatterChart([{ x: [0, 1], y: [0, 1], symbol: 'plane', symbolRotate: 90 }]) as unknown as Option
    expect(planes.series[0]?.symbol?.startsWith('path://')).toBe(true)
  })
})
