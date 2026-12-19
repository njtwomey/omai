import { describe, expect, it } from 'vitest'
import { points, scatterChart } from './points.ts'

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

describe('the edge of the markers', () => {
  type Styled = { itemStyle?: { borderColor?: string; borderWidth?: number } }
  const edge = (l: { readonly series: readonly unknown[] }, i = 0): Styled['itemStyle'] =>
    (l.series[i] as Styled).itemStyle
  it('is the background by default, which a set may drop', () => {
    const l = points(
      [
        { x: [0], y: [0] },
        { x: [1], y: [1], outline: false },
      ],
      { mode: 'dark' },
    )
    expect(edge(l, 0)).toMatchObject({ borderColor: '#0a0a0a', borderWidth: 0.8 })
    expect(edge(l, 1)?.borderColor).toBeUndefined()
  })

  it("is the caller's colour and width on every marker, so a set of colour none is drawn as rings", () => {
    const l = points([{ x: [0], y: [0], colour: 'none', size: 13, outline: false }], {
      mode: 'dark',
      outline: { colour: 'fg', width: 1.6 },
    })
    expect(edge(l)).toMatchObject({ borderColor: '#fafafa', borderWidth: 1.6 })
  })
})
