import type { SceneNode } from 'omai-engine/scene'
import { describe, expect, it } from 'vitest'
import { SYMBOLS } from '../charts/symbols.ts'
import { figure } from '../figure/figure.ts'
import { specToECharts } from './echarts.ts'
import { resolveFigure } from './resolve.ts'
import { specToScene } from './scene.ts'
import { figureSpec, pointMark } from './spec.ts'

function walk(nodes: readonly SceneNode[]): SceneNode[] {
  return nodes.flatMap((n) => (n.kind === 'group' ? [n, ...walk(n.children)] : [n]))
}

const plane = SYMBOLS.plane ?? ''
const spec = figureSpec({
  figure: figure({ width: 400, height: 300 }),
  scales: { x: { kind: 'linear', domain: [0, 4] }, y: { kind: 'linear', domain: [0, 4] } },
  panels: [
    {
      id: 'p',
      marks: [
        pointMark({ x: [1, 2], y: [1, 2], symbol: plane, rotate: [0, 90], size: 20, key: 'planes' }),
        pointMark({ x: [3], y: [3], hollow: true, size: 12, key: 'ring' }),
        pointMark({
          x: [1, 3],
          y: [3, 1],
          sizes: [10, 30],
          labels: ['small', 'big'],
          label: { weight: 'bold', colour: 'accent' },
          key: 'bubbles',
        }),
      ],
    },
  ],
})

type Datum = { symbolRotate?: number; itemStyle?: { color?: string; borderColor?: string } }
type Series = {
  name?: string
  symbol?: string
  symbolKeepAspect?: boolean
  data: Datum[]
  itemStyle: { color?: string; borderColor?: string; borderWidth?: number }
  label?: { show: boolean; fontWeight: string; formatter: (p: { dataIndex: number }) => string }
}

describe('point marks: own markers, turns, hollow markers and labels', () => {
  const r = resolveFigure(spec)
  const series = (specToECharts(r) as unknown as { series: Series[] }).series
  const nodes = walk(specToScene(r).children)

  it('resolves the angles, the hollow flag and the label style', () => {
    const [planes, ring, bubbles] = r.panels[0]?.marks ?? []
    expect(planes?.kind === 'points' && planes.rotations).toEqual([0, 90])
    expect(planes?.kind === 'points' && planes.symbol).toBe(plane)
    expect(ring?.kind === 'points' && ring.hollow).toBe(true)
    expect(bubbles?.kind === 'points' && bubbles.label?.weight).toBe('bold')
    expect(bubbles?.kind === 'points' && bubbles.label?.position).toBe('right')
  })

  it('gives ECharts the path, the turns anticlockwise, a hollow outline and a label per point', () => {
    const planes = series.find((s) => s.name === 'planes')
    expect(planes?.symbol).toBe(plane)
    expect(planes?.symbolKeepAspect).toBe(true)
    expect(planes?.data.map((d) => d.symbolRotate)).toEqual([-0, -90])
    const ring = series.find((s) => s.name === 'ring')
    expect(ring?.itemStyle.color).toBe('transparent')
    expect(ring?.itemStyle.borderColor).toBeDefined()
    const bubbles = series.find((s) => s.name === 'bubbles')
    expect(bubbles?.label?.show).toBe(true)
    expect(bubbles?.label?.fontWeight).toBe('bold')
    expect(bubbles?.label?.formatter({ dataIndex: 1 })).toBe('big')
  })

  it('draws the scene: turned path groups, an unfilled ring, labels clear of each marker', () => {
    const turned = nodes.filter((n) => n.kind === 'group' && n.rotate === 90)
    expect(turned).toHaveLength(1)
    const rings = nodes.filter((n) => n.kind === 'circle' && n.fill === 'none')
    expect(rings).toHaveLength(1)
    const texts = nodes.filter((n) => n.kind === 'text' && (n.text === 'small' || n.text === 'big'))
    expect(texts).toHaveLength(2)
    // Each label starts half its own marker's size plus four pixels right of its point.
    const circles = nodes.filter((n) => n.kind === 'circle' && n.fill !== 'none')
    const gaps = texts.map((t) => {
      if (t.kind !== 'text') return Number.NaN
      const c = circles.find((n) => n.kind === 'circle' && Math.abs(n.cy - t.y) < 1e-9)
      return c?.kind === 'circle' ? t.x - c.cx - c.r : Number.NaN
    })
    expect(gaps[0]).toBeCloseTo(4, 9)
    expect(gaps[1]).toBeCloseTo(4, 9)
    expect(texts.every((t) => t.kind === 'text' && t.weight === 'bold')).toBe(true)
  })
})
