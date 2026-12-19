import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { FAMILIES } from './_families.ts'
import { specToChartSvg, specToECharts } from './echarts.ts'
import { resolveFigure } from './resolve.ts'
import { bandMark, figureSpec, lineMark, pointMark, ruleMark } from './spec.ts'

const spec = figureSpec({
  figure: figure({ width: 640, height: 400 }),
  title: 'two panels',
  panels: [
    {
      id: 'a',
      marks: [
        bandMark({ x: [0, 1, 2], lower: [0, 1, 1], upper: [1, 2, 3], key: 'fit' }),
        lineMark({ x: [0, 1, 2], y: [0.5, 1.5, 2], key: 'fit' }),
        ruleMark({ x: 1 }),
      ],
    },
    { id: 'b', col: 1, y: 'y2', marks: [pointMark({ x: [0, 2], y: [5, 6], key: 'data' })] },
  ],
})

type Axis = { min: number; max: number; axisLabel: { customValues?: number[] } }
type Option = {
  grid: { left: number; top: number; width: number; height: number; outerBoundsMode: string }[]
  xAxis: Axis[]
  yAxis: Axis[]
  legend: { data: { name: string; icon: string }[] }
  axisPointer?: { link: { xAxisIndex: number[] }[] }
  series: { name?: string }[]
}

describe('specToECharts', () => {
  const r = resolveFigure(spec)
  const o = specToECharts(r) as unknown as Option

  it('places each grid on its panel rectangle, which ECharts may not move', () => {
    expect(o.grid.map((g) => [g.left, g.top, g.width, g.height])).toEqual(
      r.panels.map((p) => [p.rect.x, p.rect.y, p.rect.width, p.rect.height]),
    )
    expect(o.grid.every((g) => g.outerBoundsMode === 'none')).toBe(true)
  })

  it('ranges and ticks the axes as the spec resolved them', () => {
    r.panels.forEach((p, i) => {
      expect([o.xAxis[i]?.min, o.xAxis[i]?.max]).toEqual([...p.x.domain])
      expect(o.xAxis[i]?.axisLabel.customValues).toEqual([...p.x.ticks])
      expect(o.yAxis[i]?.axisLabel.customValues).toEqual([...p.y.ticks])
    })
  })

  it('has one legend for the figure, with an icon by mark kind, and links hover on the shared x scale', () => {
    expect(o.legend.data.map((d) => [d.name, d.icon.startsWith('path://') ? 'bar' : d.icon])).toEqual([
      ['fit', 'bar'],
      ['data', 'circle'],
    ])
    expect(o.axisPointer?.link).toEqual([{ xAxisIndex: [0, 1] }])
  })

  it('draws the same SVG every time', () => {
    const svg = specToChartSvg(spec)
    expect(svg.startsWith('<svg')).toBe(true)
    expect(specToChartSvg(spec)).toBe(svg)
  })
})

describe('specToECharts of the stage-1 marks', () => {
  type Cat = { type?: string; data?: string[]; inverse?: boolean }
  const of = (name: string) =>
    specToECharts(FAMILIES[name]?.() ?? figureSpec({ figure: figure(), panels: [] })) as unknown as {
      xAxis: Cat[]
      yAxis: Cat[]
      legend: { data: { name: string; icon: string }[]; orient?: string }
      graphic?: { elements: { type: string }[] }
      series: { type: string; name?: string }[]
    }

  it('draws band scales as category axes in the spec order, reversed when asked', () => {
    const o = of('cells')
    expect(o.xAxis[0]).toMatchObject({ type: 'category', data: ['cat', 'dog', 'fox'] })
    expect(o.yAxis[0]).toMatchObject({ type: 'category', inverse: true })
  })

  it('gives bars a square icon, a second y axis to secondary marks and the legend its place', () => {
    expect(of('bars').legend.data.map((d) => d.icon)).toEqual(['rect', 'rect'])
    expect(of('axes').yAxis).toHaveLength(2)
    expect(of('points').legend.orient).toBe('vertical')
  })

  it('draws colour bars and text cells as graphics, and rectangles, error bars and text as custom series', () => {
    expect(of('fields').graphic?.elements.some((e) => e.type === 'rect')).toBe(true)
    expect(of('layout').graphic?.elements.some((e) => e.type === 'text')).toBe(true)
    const kinds = new Set(of('bars').series.map((s) => s.type))
    expect(kinds.has('custom')).toBe(true)
  })
})

describe('specToECharts of a line on a band scale', () => {
  type Item = { renderItem: (p: { dataIndex: number }, api: unknown) => { shape: { points: number[][] } } }
  const cells = (x: number[], y: number[]) =>
    specToECharts(
      figureSpec({
        figure: figure({ width: 400, height: 300 }),
        scales: { x: { kind: 'band', domain: ['a', 'b', 'c'] }, y: { kind: 'linear', domain: [0, 1] } },
        panels: [{ id: 'cells', marks: [lineMark({ x, y })] }],
      }),
    ) as unknown as { series: ({ type: string } & Partial<Item>)[] }
  // A fake axis: category c centres at 100 + 20 c, y at 200 - 100 y, a band 20 wide.
  const api = {
    coord: (p: number[]): number[] => [100 + 20 * (p[0] ?? 0), 200 - 100 * (p[1] ?? 0)],
    size: (): number[] => [20, 100],
    value: (): number => 0,
  }

  it('keeps a line through the centres an ECharts line', () => {
    expect(cells([0, 1, 2], [0, 1, 0]).series.map((s) => s.type)).toEqual(['line'])
  })

  it('draws a line on the edges of the bands in pixels, where a line series would snap to the centres', () => {
    const [s] = cells([-0.5, 2.5], [0.5, 0.5]).series
    expect(s?.type).toBe('custom')
    expect(s?.renderItem?.({ dataIndex: 0 }, api).shape.points).toEqual([
      [90, 150],
      [150, 150],
    ])
  })
})
