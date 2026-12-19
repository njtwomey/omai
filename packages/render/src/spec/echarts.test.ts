import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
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
