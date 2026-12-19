import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { resolveFigure, scaleDomains } from './resolve.ts'
import { bandMark, fieldMark, figureSpec, lineMark, type PanelSpec, pointMark, ruleMark } from './spec.ts'

const fig = figure({ width: 640, height: 400 })

describe('colours owned by the figure', () => {
  it('gives layers of different keys different colours, and one key one colour across panels', () => {
    const r = resolveFigure(
      figureSpec({
        figure: fig,
        panels: [
          { id: 'a', marks: [lineMark({ y: [1, 2], key: 'a' }), lineMark({ y: [1, 3], key: 'b' })] },
          {
            id: 'b',
            col: 1,
            marks: [pointMark({ x: [0, 1], y: [0, 1], key: 'c' }), lineMark({ y: [2, 1], key: 'a' })],
          },
        ],
      }),
    )
    const colour = (p: number, m: number): string | undefined => {
      const mark = r.panels[p]?.marks[m]
      return mark !== undefined && 'colour' in mark ? mark.colour : undefined
    }
    expect(new Set([colour(0, 0), colour(0, 1), colour(1, 0)]).size).toBe(3)
    expect(colour(1, 1)).toBe(colour(0, 0))
  })

  it('lets a mark fix its colour, keeps rules muted and gives categorical classes the first colours', () => {
    const r = resolveFigure(
      figureSpec({
        figure: fig,
        scales: { colour: { kind: 'categorical', domain: ['x', 'y'] } },
        panels: [
          {
            id: 'p',
            marks: [
              lineMark({ y: [1, 2], key: 'own', colour: '#123456' }),
              pointMark({ x: [0, 1, 2], y: [0, 1, 2], classes: ['x', 'y', 'x'] }),
              lineMark({ y: [3, 4], key: 'next' }),
              ruleMark({ x: 1 }),
            ],
          },
        ],
      }),
    )
    const marks = r.panels[0]?.marks ?? []
    const colours = marks.map((m) => ('colour' in m ? m.colour : undefined))
    expect(colours).toEqual(['#123456', '#1f77b4', '#ff7f0e', '#2ca02c', '#737373'])
    expect(r.legend.entries.map((e) => [e.label, e.icon])).toEqual([
      ['own', 'line'],
      ['x', 'points'],
      ['y', 'points'],
      ['next', 'line'],
    ])
  })

  it('shows a key drawn as a band and a line with the line icon', () => {
    const x = [0, 1]
    const r = resolveFigure(
      figureSpec({
        figure: fig,
        panels: [{ id: 'p', marks: [bandMark({ x, lower: x, upper: x, key: 'k' }), lineMark({ x, y: x, key: 'k' })] }],
      }),
    )
    expect(r.legend.entries).toEqual([{ label: 'k', colour: '#1f77b4', icon: 'line' }])
  })
})

describe('scale domains', () => {
  const panel = (marks: PanelSpec['marks']): PanelSpec => ({ id: 'p', marks })

  it('takes a tight field covering the points as the domain, unpadded', () => {
    const spec = figureSpec({
      figure: fig,
      panels: [
        panel([
          fieldMark({
            x: [-4, 4],
            y: [-2, 2],
            values: [
              [0, 1],
              [1, 0],
            ],
          }),
          pointMark({ x: [-1, 3], y: [0, 1] }),
        ]),
      ],
    })
    expect(scaleDomains(spec)).toMatchObject({ x: [-4, 4], y: [-2, 2], colour: [0, 1] })
  })

  it('pads when a mark reaches outside the field, ignores rules and keeps zero when asked', () => {
    const spec = figureSpec({
      figure: fig,
      scales: { y: { kind: 'linear', zero: true } },
      panels: [
        panel([
          fieldMark({
            x: [0, 1],
            y: [2, 3],
            values: [
              [0, 1],
              [1, 0],
            ],
          }),
          lineMark({ x: [0, 2], y: [2, 3] }),
          ruleMark({ x: 50 }),
        ]),
      ],
    })
    const d = scaleDomains(spec)
    expect(d['x']?.[0]).toBeCloseTo(-0.08)
    expect(d['x']?.[1]).toBeCloseTo(2.08)
    expect(d['y']?.[0]).toBe(0)
  })

  it('fits a log scale to the positive values', () => {
    const spec = figureSpec({
      figure: fig,
      scales: { y: { kind: 'log' } },
      panels: [panel([lineMark({ y: [0, -1, 10, 100] })])],
    })
    expect(scaleDomains(spec)['y']).toEqual([5, 200])
  })
})

describe('a grid of panels on shared scales', () => {
  const spec = figureSpec({
    figure: figure({ width: 860, height: 480 }),
    panels: [0, 1, 2, 3, 4, 5].map((k) => ({
      id: `p${k}`,
      row: Math.floor(k / 3),
      col: k % 3,
      marks: [lineMark({ x: [0, 10 * (k + 1)], y: [0, k + 1] })],
    })),
  })
  const r = resolveFigure(spec)

  it('gives every panel the domain and ticks of the whole scale', () => {
    const xs = r.panels.map((p) => p.x.domain)
    expect(new Set(xs.map(String)).size).toBe(1)
    expect(new Set(r.panels.map((p) => p.y.ticks.join())).size).toBe(1)
    expect(r.panels[0]?.x.domain[1]).toBeCloseTo(62.4)
  })

  it('shows x labels on the bottom row and y labels on the left column only', () => {
    expect(r.panels.map((p) => p.x.showLabels)).toEqual([false, false, false, true, true, true])
    expect(r.panels.map((p) => p.y.showLabels)).toEqual([true, false, false, true, false, false])
  })

  it('puts ticks on multiples of the step inside the domain', () => {
    for (const a of [r.panels[0]?.x, r.panels[0]?.y]) {
      const step = a?.step ?? 0
      for (const t of a?.ticks ?? []) {
        expect(Math.abs(t / step - Math.round(t / step))).toBeLessThan(1e-9)
        expect(t).toBeGreaterThanOrEqual(a?.domain[0] ?? 0)
        expect(t).toBeLessThanOrEqual(a?.domain[1] ?? 0)
      }
    }
  })
})

describe('colour bars', () => {
  it('narrows a panel with a sequential field and puts its bar beside it', () => {
    const r = resolveFigure(
      figureSpec({
        figure: fig,
        scales: { colour: { kind: 'sequential', label: 'density' } },
        panels: [
          {
            id: 'p',
            marks: [
              fieldMark({
                x: [0, 1],
                y: [0, 1],
                values: [
                  [0, 1],
                  [2, 3],
                ],
              }),
            ],
          },
        ],
      }),
    )
    const p = r.panels[0]
    expect(p?.colourBar).toMatchObject({ min: 0, max: 3, label: 'density' })
    expect(p?.colourBar?.rect.x).toBe((p?.rect.x ?? 0) + (p?.rect.width ?? 0) + 12)
    expect((p?.rect.x ?? 0) + (p?.rect.width ?? 0) + 64).toBeLessThanOrEqual(fig.width - fig.padding.right)
  })
})
