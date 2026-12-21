import * as echarts from 'echarts'
import { normal } from 'omai-engine/dists'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { withMarginals } from '../figure/grid.ts'
import { barChart, histogram, paretoChart } from './bars.ts'
import { subplots } from './compose.ts'
import { boxPlot, densityChart, violinPlot } from './distributions.ts'
import { confusionMatrixChart, intervalChart, rocChart } from './evaluation.ts'
import { contours, decisionRegions, fieldArrows, streamlines, vectorField } from './fields.ts'
import { fn, referenceLines, riemann } from './functions.ts'
import { heatmapChart } from './heatmap.ts'
import { band, lineChart, lines } from './lines.ts'
import { cartesian } from './plot.ts'
import { points, scatterChart } from './points.ts'

// Every builder's option renders through ECharts' server-side SVG renderer without errors.
function render(option: echarts.EChartsCoreOption): string {
  const chart = echarts.init(null, null, { renderer: 'svg', ssr: true, width: 640, height: 400 })
  chart.setOption(option)
  const svg = chart.renderToSVGString()
  chart.dispose()
  return svg
}

describe('server-side rendering', () => {
  it('renders the cartesian builders', () => {
    const options = [
      lineChart(
        [
          { y: [1, 3, 2], name: 'a' },
          { y: [2, 2, 1], name: 'b', dash: 'dashed' },
        ],
        { title: 'lines' },
      ),
      cartesian([band([{ x: [0, 1, 2], lower: [0, 1, 0], upper: [1, 2, 2] }]), lines([{ y: [0.5, 1.5, 1] }])]),
      scatterChart([{ x: [0, 1, 2], y: [1, 0, 1], groups: [0, 1, 1] }]),
      barChart(['a', 'b'], [{ values: [1, 2], errors: [0.1, 0.2] }]),
      cartesian([histogram([0, 1, 1, 2, 3, 3, 3])]),
      paretoChart(['a', 'b', 'c'], [3, 1, 2]),
      densityChart([{ name: 'n', dist: normal(0, 1) }]),
      cartesian([boxPlot([{ name: 'a', values: [1, 2, 3, 9] }])]),
      cartesian([violinPlot([{ name: 'a', values: [1, 2, 2, 3] }])]),
      heatmapChart(
        [
          [0, 1],
          [2, 3],
        ],
        { label: 'z' },
      ),
      confusionMatrixChart(
        [
          [5, 1],
          [0, 4],
        ],
        ['x', 'y'],
      ),
      cartesian([
        decisionRegions([
          [
            [0.9, 0.2],
            [0.6, 0.1],
          ],
          [
            [0.1, 0.8],
            [0.4, 0.9],
          ],
        ]),
        contours(
          [
            [0, 1],
            [1, 2],
          ],
          { levels: [0.5, 1.5] },
        ),
      ]),
      cartesian([
        vectorField(fieldArrows((x, y) => [-y, x], { x: [-1, 1], y: [-1, 1], n: 5 })),
        streamlines([
          [
            [0, 0],
            [1, 1],
            [2, 1],
          ],
        ]),
      ]),
      cartesian([
        fn(Math.tan, [-3, 3]),
        riemann(Math.sin, [0, 3], 6),
        referenceLines({ x: [1.5], y: [{ value: 0, label: 'zero' }] }),
      ]),
      rocChart({ fpr: [0, 0.2, 1], tpr: [0, 0.7, 1], thresholds: [Infinity, 0.5, 0] }),
      intervalChart([{ name: 'a', value: { value: 1, interval: [0.5, 1.5] } }], { reference: 0 }),
      subplots(withMarginals(), {
        main: { layers: [points([{ x: [0, 1, 2], y: [1, 2, 0] }])] },
        top: { layers: [histogram([0, 1, 2], { bins: 2 })] },
        right: { layers: [histogram([1, 2, 0], { bins: 2, horizontal: true })] },
      }),
    ]
    for (const o of options) expect(render(o)).toContain('<svg')
  })

  it('keeps the title of a log y axis inside the figure', () => {
    // The powers of ten are wide labels, and ECharts moves the title out past them: it was drawn left of x = 0.
    const svg = render(
      cartesian([lines([{ x: [1, 2, 3], y: [1, 1e-6, 1e-12] }])], {
        y: { label: 'excess objective', scale: 'log' },
      }),
    )
    // The rotated title: `matrix(0,-1,1,0,e,f)` maps the text's own y to x = y + e, and the text is 11 px high.
    const m = /<text[^>]*y="([-\d.]+)" transform="matrix\(0,-1,1,0,([-\d.]+),[-\d.]+\)"[^>]*>excess objective</.exec(
      svg,
    )
    expect(m).not.toBeNull()
    const centre = Number(m?.[1]) + Number(m?.[2])
    expect(centre - 5.5).toBeGreaterThanOrEqual(0)
  })

  it('keeps axis titles inside a figure whose padding is too small for them', () => {
    const fig = figure({ width: 400, height: 250, padding: { top: 10, right: 10, bottom: 10, left: 20 } })
    const svg = render(
      cartesian([lines([{ x: [0, 1, 2], y: [-4, 0, 4] }])], {
        figure: fig,
        x: { label: 'reading' },
        y: { label: 'value' },
      }),
    )
    const y = /<text[^>]*y="([-\d.]+)" transform="matrix\(0,-1,1,0,([-\d.]+),[-\d.]+\)"[^>]*>value</.exec(svg)
    const x = /<text[^>]*y="([-\d.]+)" transform="translate\([-\d.]+ ([-\d.]+)\)"[^>]*>reading</.exec(svg)
    expect(Number(y?.[1]) + Number(y?.[2]) - 5.5).toBeGreaterThanOrEqual(0)
    expect(Number(x?.[1]) + Number(x?.[2]) + 5.5).toBeLessThanOrEqual(250)
  })

  it('stretches a heatmap over its plotting box (no letterboxed cells)', () => {
    // A wide grid of square cells in a box of another shape: the SVG <image> keeps the picture's aspect unless its own
    // width and height have that aspect, so it is drawn at its size in pixels and scaled onto the box.
    const z = [
      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ]
    const option = heatmapChart(z, { smooth: 'cells' }) as { grid: { width: number; height: number }[] }
    const svg = render(option)
    const m =
      /<image[^>]*href="data:image\/png;base64,([^"]+)"[^>]*width="([\d.]+)" height="([\d.]+)" transform="matrix\(([\d.]+),0,0,([\d.]+),/.exec(
        svg,
      )
    expect(m).not.toBeNull()
    // The PNG's own size, from its header.
    const png = atob(m?.[1] ?? '')
    const word = (at: number): number =>
      ((png.charCodeAt(at) * 256 + png.charCodeAt(at + 1)) * 256 + png.charCodeAt(at + 2)) * 256 +
      png.charCodeAt(at + 3)
    const [width, height, sx, sy] = [m?.[2], m?.[3], m?.[4], m?.[5]].map(Number) as [number, number, number, number]
    expect([width, height]).toEqual([word(16), word(20)])
    const grid = option.grid[0] as { width: number; height: number }
    expect(width * sx).toBeCloseTo(grid.width, 0)
    expect(height * sy).toBeCloseTo(grid.height, 0)
  })

  it('labels a log axis of many decades at more than two of them', () => {
    // ECharts' own log ticks go from every decade to every tenth one at ten decades: 1e-12 to 1 was labelled 1 and 1e-10.
    const svg = render(cartesian([lines([{ x: [1, 2, 3], y: [1, 1e-6, 1e-12] }])], { y: { scale: 'log' } }))
    const labels = [...svg.matchAll(/<text[^>]*>(10[^<]*)</g)].map((m) => m[1])
    expect(labels).toEqual(expect.arrayContaining(['10⁻¹²', '10⁻⁶', '10⁻²']))
  })
})
