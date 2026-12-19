import { describe, expect, it } from 'vitest'
import { linkStore } from '../figure/linking.ts'
import { linkHandlers, tooltipAt, withLinks } from '../spec/links.ts'
import { barSelection, resolveFigure } from '../spec/resolve.ts'
import { specToScene } from '../spec/scene.ts'
import { sceneToSvg } from '../svg/svg.ts'
import { heatmapChart, heatmapSpec } from './heatmap.ts'

const z = [
  [0, 1, 2],
  [3, 4, 5],
]

describe('heatmapSpec', () => {
  it('paints the field on its colour scale and writes the hover text of each cell', () => {
    const spec = heatmapSpec(z, { smooth: 'cells', cellText: (v, r, c) => `${r},${c}: ${v}` })
    const [field, cells] = spec.panels[0]?.marks ?? []
    expect(field?.kind).toBe('field')
    expect(cells?.kind === 'rects' ? cells.tooltip : undefined).toEqual([
      '0,0: 0',
      '0,1: 1',
      '0,2: 2',
      '1,0: 3',
      '1,1: 4',
      '1,2: 5',
    ])
    expect(spec.scales['colour']).toMatchObject({ kind: 'sequential', domain: [0, 5] })
    expect(heatmapSpec(z, { centre: 2 }).scales['colour']?.kind).toBe('diverging')
    expect(heatmapSpec(z, { colourBar: false }).scales['colour']).toMatchObject({ bar: 'none' })
  })

  it('hovers a cell with its text, in the spec tooltip, the ECharts option and the scene', () => {
    const spec = heatmapSpec(z, { smooth: 'cells', cellText: (v) => `value ${v}` })
    const r = resolveFigure(spec)
    const p = r.panels[0]
    if (p === undefined) throw new Error('no panel')
    // The middle of the top right cell (row 1, col 2).
    const px = p.rect.x + (p.rect.width * 5) / 6
    const py = p.rect.y + p.rect.height / 4
    expect(tooltipAt(r, px, py)?.rows.map((row) => row.value)).toContain('value 5')
    const svg = sceneToSvg(specToScene(spec))
    expect(svg).toContain('<title>value 5</title>')
    const option = heatmapChart(z, { smooth: 'cells', cellText: (v) => `a<b ${v}` }) as {
      series: { tooltip?: { formatter?: (p: unknown) => string } }[]
    }
    const hover = option.series.find((s) => s.tooltip?.formatter !== undefined)
    expect(hover?.tooltip?.formatter?.({ value: [0, 0, 0, 0, 4] })).toBe('a&lt;b 4')
  })
})

describe('a colour-bar range selection', () => {
  it('is dragged along the bar, dims the field and shows on the bar; a click clears it', () => {
    const spec = heatmapSpec(z, { smooth: 'cells' })
    const link = linkStore()
    const drawn = () => resolveFigure(withLinks(spec, link.get()))
    const bar = drawn().colourBars[0]
    if (bar === undefined) throw new Error('no bar')
    const h = linkHandlers(link, drawn)
    const x = bar.rect.x + bar.rect.width / 2
    const yOf = (v: number): number => bar.rect.y + bar.rect.height * (1 - v / 5)
    h.down(x, yOf(1))
    h.move(x, yOf(3))
    h.up(x, yOf(3))
    const range = link.get().colourRange
    expect(range?.scale).toBe('colour')
    expect(range?.range[0]).toBeCloseTo(1)
    expect(range?.range[1]).toBeCloseTo(3)
    const shown = drawn()
    expect(shown.colourBars[0]?.selected).toEqual(range?.range)
    expect(barSelection(shown.colourBars[0] ?? bar)?.top).toBeCloseTo(yOf(3))
    const field = withLinks(spec, link.get()).panels[0]?.marks[0]
    expect(field?.kind === 'field' ? field.selected : undefined).toEqual(range?.range)
    // The same selected field while the range holds: the field is not painted again at a hover.
    expect(withLinks(spec, { ...link.get(), hover: 1 }).panels[0]?.marks[0]).toBe(field)
    h.down(x, yOf(2))
    h.up(x, yOf(2))
    expect(link.get().colourRange).toBeUndefined()
  })
})
