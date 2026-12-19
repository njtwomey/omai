import type { Scene, SceneNode } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { sceneToSvg } from '../svg/svg.ts'
import { resolveFigure } from './resolve.ts'
import { specToScene } from './scene.ts'
import { bandMark, figureSpec, lineMark, pointMark, ruleMark } from './spec.ts'

function walk(nodes: readonly SceneNode[]): SceneNode[] {
  return nodes.flatMap((n) => (n.kind === 'group' ? [n, ...walk(n.children)] : [n]))
}

// A spec whose y scale is fixed narrower than the data, so marks must be clipped to the plot.
const spec = figureSpec({
  figure: figure({ width: 400, height: 300 }),
  scales: { x: { kind: 'linear', domain: [0, 4] }, y: { kind: 'linear', domain: [0, 1] } },
  panels: [
    {
      id: 'p',
      marks: [
        lineMark({ x: [0, 1, 2, 3, 4], y: [0.5, 2, 0.5, Number.NaN, 0.5] }),
        bandMark({ x: [0, 4], lower: [-1, -1], upper: [0.5, 3] }),
        pointMark({ x: [1, 2, 9], y: [0.5, 5, 0.5] }),
        ruleMark({ x: 2 }),
        ruleMark({ x: 7 }),
      ],
    },
  ],
})

describe('specToScene', () => {
  const r = resolveFigure(spec)
  const s: Scene = specToScene(r)
  const nodes = walk(s.children)
  const rect = r.panels[0]?.rect ?? { x: 0, y: 0, width: 0, height: 0 }
  const inside = ([x, y]: readonly [number, number]): boolean =>
    x >= rect.x - 1e-6 && x <= rect.x + rect.width + 1e-6 && y >= rect.y - 1e-6 && y <= rect.y + rect.height + 1e-6

  it('is the figure size on the theme background', () => {
    expect([s.width, s.height, s.background]).toEqual([400, 300, '#ffffff'])
  })

  it('clips lines and bands to the plot and drops points outside it', () => {
    const paths = nodes.filter((n) => n.kind === 'path')
    expect(paths.length).toBeGreaterThanOrEqual(3)
    for (const p of paths) if (p.kind === 'path') expect(p.points.every(inside)).toBe(true)
    expect(nodes.filter((n) => n.kind === 'circle')).toHaveLength(1)
  })

  it('draws a rule inside the domain across the plot and none outside it', () => {
    const rules = nodes.filter((n) => n.kind === 'line' && n.dash !== undefined)
    expect(rules).toHaveLength(1)
    expect(rules[0]).toMatchObject({ y1: rect.y, y2: rect.y + rect.height })
  })

  it('writes the resolved tick labels', () => {
    const texts = nodes.flatMap((n) => (n.kind === 'text' ? [n.text] : []))
    for (const label of [...(r.panels[0]?.x.tickLabels ?? []), ...(r.panels[0]?.y.tickLabels ?? [])])
      expect(texts).toContain(label)
  })

  it('writes the same SVG every time', () => {
    expect(sceneToSvg(specToScene(spec))).toBe(sceneToSvg(s))
  })
})
