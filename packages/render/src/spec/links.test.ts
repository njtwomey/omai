import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { panelAt, withLinks } from './links.ts'
import { resolveFigure } from './resolve.ts'
import { figureSpec, lineMark } from './spec.ts'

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
