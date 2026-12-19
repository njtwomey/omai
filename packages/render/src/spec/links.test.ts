import { circle, group, rect, scene } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { linkStore } from '../figure/linking.ts'
import { specToECharts } from './echarts.ts'
import { highlightScene, linkHandlers, linkHit, panelAt, tooltipAt, withLinks } from './links.ts'
import { type ResolvedFigure, resolveFigure } from './resolve.ts'
import { specToScene } from './scene.ts'
import { barMark, figureSpec, lineMark, pointMark } from './spec.ts'

const spec = figureSpec({
  figure: figure({ width: 600, height: 300 }),
  scales: {
    step: { kind: 'linear', domain: [0, 100] },
    y: { kind: 'linear', domain: [0, 1] },
    rate: { kind: 'log', domain: [0.001, 10] },
  },
  panels: [
    { id: 'loss', x: 'step', marks: [lineMark({ y: [1, 0] })] },
    { id: 'acc', col: 1, x: 'step', marks: [lineMark({ y: [0, 1] })] },
    { id: 'lr', col: 2, x: 'rate', marks: [lineMark({ x: [0.01, 1], y: [0, 1] })] },
  ],
})

describe('panelAt', () => {
  const r = resolveFigure(spec)
  it('reads a pixel as data on the panel under it, linear and log', () => {
    const [a, , c] = r.panels
    const hit = panelAt(r, (a?.rect.x ?? 0) + (a?.rect.width ?? 0) / 4, (a?.rect.y ?? 0) + (a?.rect.height ?? 0) / 2)
    expect(hit?.panel).toBe('loss')
    expect(hit?.x).toBeCloseTo(25)
    expect(hit?.y).toBeCloseTo(0.5)
    const log = panelAt(r, (c?.rect.x ?? 0) + (c?.rect.width ?? 0) / 2, c?.rect.y ?? 0)
    expect(log?.xScale).toBe('rate')
    expect(log?.x).toBeCloseTo(0.1)
  })

  it('finds nothing between panels or in the margins', () => {
    expect(panelAt(r, 1, 1)).toBeUndefined()
    const [a, b] = r.panels
    const gap = ((a?.rect.x ?? 0) + (a?.rect.width ?? 0) + (b?.rect.x ?? 0)) / 2
    expect(panelAt(r, gap, (a?.rect.y ?? 0) + 10)).toBeUndefined()
  })
})

describe('withLinks', () => {
  it('marks the pointer on every panel on its scale and no other', () => {
    const linked = withLinks(spec, { selection: [], pointer: { x: 40, scale: 'step' } })
    expect(linked.panels.map((p) => p.marks.length)).toEqual([2, 2, 1])
    expect(linked.panels[1]?.marks[1]).toMatchObject({ kind: 'rule', x: 40 })
    expect(withLinks(spec, { selection: [] })).toBe(spec)
  })
})

// A chart and a scene in one figure: points with ids beside a scene whose nodes carry the same ids.
const world = scene(200, 100, [
  rect(0, 0, 200, 100, { fill: 'none' }),
  group([circle(50, 50, 10, { id: 'a', fill: 'accent' }), circle(150, 50, 10, { id: 'b', fill: 'accent' })]),
])
const composed = figureSpec({
  figure: figure({ width: 640, height: 300 }),
  scales: { x: { kind: 'linear', domain: [0, 10] }, y: { kind: 'linear', domain: [0, 10] } },
  panels: [
    {
      id: 'p',
      marks: [
        pointMark({ x: [2, 8], y: [5, 5], ids: ['a', 'b'], tooltip: ['node a', 'node b'], key: 'nodes' }),
        lineMark({ x: [0, 5, 10], y: [1, 2, 3], key: 'loss' }),
      ],
    },
  ],
  scenes: [{ id: 'world', col: 1, scene: world, title: 'World' }],
})
const centre = (r: ResolvedFigure, x: number, y: number): readonly [number, number] => {
  const p = r.panels[0]
  if (p === undefined) throw new Error('no panel')
  return [p.rect.x + (x / 10) * p.rect.width, p.rect.y + (1 - y / 10) * p.rect.height]
}

describe('scene cells', () => {
  const r = resolveFigure(composed)
  it('lay a scene out beside the panel at its own aspect, centred in its cell', () => {
    const [c] = r.scenes
    expect(c?.id).toBe('world')
    expect((c?.box.width ?? 0) / (c?.box.height ?? 1)).toBeCloseTo(2)
    expect(c?.box.x).toBeGreaterThan((r.panels[0]?.rect.x ?? 0) + (r.panels[0]?.rect.width ?? 0))
    expect(c?.scale).toBeCloseTo((c?.box.width ?? 0) / 200)
  })

  it('draw in both backends: a scaled group in the scene, an image graphic in ECharts', () => {
    const s = specToScene(r)
    const g = s.children.find((n) => n.kind === 'group' && n.scale === r.scenes[0]?.scale)
    expect(g).toBeDefined()
    expect(s.children.some((n) => n.kind === 'text' && n.text === 'World')).toBe(true)
    const option = specToECharts(r) as { graphic?: { elements?: readonly { type?: string }[] } }
    expect(option.graphic?.elements?.some((e) => e.type === 'image')).toBe(true)
  })
})

describe('linkHit and tooltipAt', () => {
  const r = resolveFigure(composed)
  it('find the datum by id near the pointer, and the scene node under it', () => {
    const [px, py] = centre(r, 2, 5)
    expect(linkHit(r, px + 3, py).id).toBe('a')
    expect(linkHit(r, px + 30, py).id).toBeUndefined()
    const c = r.scenes[0]
    if (c === undefined) throw new Error('no scene')
    expect(linkHit(r, c.box.x + 150 * c.scale, c.box.y + 50 * c.scale)).toEqual({ scene: 'world', id: 'b' })
  })

  it('give a row per mark at the pointer, with the own text of a mark per datum', () => {
    const [px, py] = centre(r, 2, 5)
    const tip = tooltipAt(r, px, py)
    expect(tip?.rows.map((x) => [x.label, x.value])).toEqual([
      ['nodes', 'node a'],
      ['loss', '1'],
    ])
    const c = r.scenes[0]
    if (c === undefined) throw new Error('no scene')
    expect(tooltipAt(r, c.box.x + 50 * c.scale, c.box.y + 50 * c.scale)).toEqual({ title: 'a', rows: [] })
  })

  it('read bars by the pointer inside them', () => {
    const bars = resolveFigure(
      figureSpec({
        figure: figure({ width: 400, height: 300 }),
        scales: { x: { kind: 'band', domain: ['p', 'q'] }, y: { kind: 'linear', domain: [0, 10] } },
        panels: [{ id: 'b', marks: [barMark({ at: ['p', 'q'], value: [4, 8], ids: ['P', 'Q'], key: 'n' })] }],
      }),
    )
    const p = bars.panels[0]
    if (p === undefined) throw new Error('no panel')
    const x = p.rect.x + p.rect.width * 0.75
    const y = p.rect.y + p.rect.height * 0.5
    expect(linkHit(bars, x, y).id).toBe('Q')
    expect(tooltipAt(bars, x, y)?.rows).toEqual([{ label: 'n', colour: expect.any(String), value: '8' }])
  })
})

describe('linked state drawn on a spec', () => {
  it('rings the hovered and selected data, zooms the scale, shades the brush, and marks the scene nodes', () => {
    const linked = withLinks(composed, {
      selection: ['b'],
      hover: 'a',
      zoom: [2, 6],
      brush: { x: [1, 3] },
    })
    expect(linked.scales['x']).toMatchObject({ domain: [2, 6] })
    const marks = linked.panels[0]?.marks ?? []
    expect(marks.map((m) => m.kind)).toEqual(['points', 'line', 'points', 'span'])
    expect(marks[2]).toMatchObject({ x: [2, 8], colour: 'fg' })
    const nodes = linked.scenes?.[0]?.scene.children[1]
    expect(nodes?.kind === 'group' && nodes.children.map((n) => n.kind === 'circle' && n.stroke)).toEqual([
      'accent',
      'accent',
    ])
  })

  it('highlightScene keeps a scene with none of the ids as it is', () => {
    expect(highlightScene(world, ['z'])).toBe(world)
    expect(highlightScene(world, [])).toBe(world)
  })
})

describe('linkHandlers', () => {
  const r = resolveFigure(composed)
  it('write the pointer and the hovered datum, clear them on leave, and toggle the selection on a click', () => {
    const link = linkStore()
    const h = linkHandlers(link, () => r)
    const [px, py] = centre(r, 2, 5)
    h.move(px, py)
    expect(link.get()).toMatchObject({ hover: 'a', pointer: { scale: 'x' } })
    expect(link.get().pointer?.x).toBeCloseTo(2)
    h.click(px, py)
    expect(link.get().selection).toEqual(['a'])
    h.leave()
    expect(link.get().hover).toBeUndefined()
    expect(link.get().pointer).toBeUndefined()
    h.click(px, py)
    expect(link.get().selection).toEqual([])
  })

  it('hover on a scene node writes its id, and seeks on a panel off the data', () => {
    const link = linkStore()
    const h = linkHandlers(link, () => r, { seekScale: 'x', steps: { start: 0, end: () => 8 } })
    const c = r.scenes[0]
    if (c === undefined) throw new Error('no scene')
    h.move(c.box.x + 150 * c.scale, c.box.y + 50 * c.scale)
    expect(link.get().hover).toBe('b')
    expect(link.get().pointer).toBeUndefined()
    const [px, py] = centre(r, 9.6, 9)
    h.click(px, py)
    expect(link.get().step).toBe(8)
  })

  it('brush on a drag, zoom about the pointer on the wheel, and reset on a double click', () => {
    const link = linkStore()
    const h = linkHandlers(link, () => r, { brush: true, zoom: true })
    const [ax, ay] = centre(r, 2, 2)
    const [bx, by] = centre(r, 4, 6)
    h.down(ax, ay)
    h.move(bx, by)
    h.up(bx, by)
    const b = link.get().brush
    expect(b?.x?.[0]).toBeCloseTo(2)
    expect(b?.x?.[1]).toBeCloseTo(4)
    expect(b?.y?.[1]).toBeCloseTo(6)
    const [cx, cy] = centre(r, 5, 5)
    h.wheel(cx, cy, 1)
    expect(link.get().zoom?.[0]).toBeCloseTo(1)
    expect(link.get().zoom?.[1]).toBeCloseTo(9)
    expect(link.get().zoomScale).toBe('x')
    h.reset()
    expect(link.get().zoom).toBeUndefined()
  })
})
