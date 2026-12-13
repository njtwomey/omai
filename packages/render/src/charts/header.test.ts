import * as echarts from 'echarts'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { headerLayout, legendRows, textWidth } from './_header.ts'
import { lines } from './lines.ts'
import { parallelLayout } from './multivariate.ts'
import { cartesian, plotRectOf } from './plot.ts'

function svgOf(option: echarts.EChartsCoreOption, width: number, height: number): string {
  const chart = echarts.init(null, null, { renderer: 'svg', ssr: true, width, height })
  chart.setOption(option)
  const svg = chart.renderToSVGString()
  chart.dispose()
  return svg
}

// Where the text element reading `text` is drawn.
function at(svg: string, text: string): { readonly x: number; readonly y: number } {
  const found = [...svg.matchAll(/<text[^>]*transform="translate\(([-\d.]+) ([-\d.]+)\)"[^>]*>([^<]*)</g)].find(
    (m) => m[3] === text,
  )
  if (found === undefined) throw new Error(`no text '${text}' in the chart`)
  return { x: Number(found[1]), y: Number(found[2]) }
}

const names = ['leave-one-out error', 'true error', 'empirical Bayes λ']
const series = names.map((name, i) => ({ name, x: [0, 1], y: [i, 1 - i] }))
const title = 'cross-validation and the truth'

describe('a title and a legend', () => {
  it('puts a legend that does not fit beside the title on a row below it, with room above the plot', () => {
    const fig = figure({ width: 340 })
    const svg = svgOf(cartesian([lines(series)], { figure: fig, title }), fig.width, fig.height)
    expect(at(svg, names[0] as string).y - at(svg, title).y).toBeGreaterThan(fig.fontSize + 4)
    const { rect } = plotRectOf([lines(series)], { figure: fig, title })
    expect(rect.y).toBeGreaterThan(at(svg, names[0] as string).y + fig.fontSize / 2)
  })

  it('keeps them on one line, and the figure padding, where both fit', () => {
    const fig = figure()
    const two = series.slice(0, 2)
    const svg = svgOf(cartesian([lines(two)], { figure: fig, title: 'error' }), fig.width, fig.height)
    expect(Math.abs(at(svg, 'true error').y - at(svg, 'error').y)).toBeLessThan(10)
    expect(plotRectOf([lines(two)], { figure: fig, title: 'error' }).rect.y).toBe(fig.padding.top)
  })

  it('needs no room of its own without a title or without names', () => {
    const fig = figure({ width: 340 })
    expect(headerLayout(fig, undefined, names)).toEqual({ top: 0 })
    expect(headerLayout(fig, title, [])).toEqual({ top: 0 })
  })

  it('reserves no row for an untitled legend that fits on one line', () => {
    const fig = figure({ width: 350, aspect: 1 })
    for (const pair of [
      ['L-curve', 'corner and discrepancy'],
      // TeX is measured as it is drawn, not as written.
      [String.raw`$\alpha_t$ of the forward pass`, String.raw`$\beta_t$ of the backward pass`],
    ]) {
      const layers = [lines(pair.map((name) => ({ name, x: [0, 1], y: [0, 1] })))]
      expect(plotRectOf(layers, { figure: fig }).rect.y).toBe(fig.padding.top)
    }
  })

  it('never reserves fewer rows than ECharts draws', () => {
    const sets = [
      ['L-curve', 'corner and discrepancy'],
      ['gradientDescent', 'conjugateGradient', 'newton', 'bfgs', 'lbfgs', 'coordinateDescent', 'gradient'],
      ['a rather long series name', 'another rather long name', 'and a third long one'],
    ]
    for (const width of [260, 350, 600]) {
      for (const set of sets) {
        const fig = figure({ width, height: 400 })
        const layers = [lines(set.map((name) => ({ name, x: [0, 1], y: [0, 1] })))]
        const svg = svgOf(cartesian(layers, { figure: fig }), width, 400)
        const drawn = new Set(set.map((name) => at(svg, name).y)).size
        // Widths are estimates, so a legend within a few percent of the width may be given a row it does not use.
        expect(legendRows(fig, set), `${width} ${set[0]}`).toBeGreaterThanOrEqual(drawn)
      }
    }
  })

  it('estimates narrow letters as narrower than wide ones', () => {
    expect(textWidth('iii', 10)).toBeLessThan(textWidth('mmm', 10))
  })

  it('moves the axes of parallel coordinates down with the legend', () => {
    const table = {
      columns: ['a', 'b'],
      rows: [
        [0, 1],
        [1, 0],
      ],
      groups: [0, 1],
    }
    const narrow = figure({ width: 200 })
    expect(parallelLayout(table, { figure: narrow }).top).toBe(58)
    expect(parallelLayout(table, { figure: narrow, title: 'a long title of a chart' }).top).toBeGreaterThan(58)
  })
})
