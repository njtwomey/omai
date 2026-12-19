import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { axisScale } from './plot.ts'
import { resolveFigure, scaleDomains } from './resolve.ts'
import { specToScene } from './scene.ts'
import {
  bandMark,
  barMark,
  type FigureSpec,
  fieldMark,
  figureSpec,
  lineMark,
  type PanelSpec,
  pointMark,
  ruleMark,
} from './spec.ts'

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
    expect(colours).toEqual(['#123456', '#1f77b4', '#ff7f0e', '#2ca02c', '#a3a3a3'])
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
    const bar = r.colourBars[0]
    expect(bar).toMatchObject({ scale: 'colour', panel: 'p', min: 0, max: 3, label: 'density' })
    expect(bar?.rect.x).toBe((p?.rect.x ?? 0) + (p?.rect.width ?? 0) + 12)
    expect((p?.rect.x ?? 0) + (p?.rect.width ?? 0) + 64).toBeLessThanOrEqual(fig.width - fig.padding.right)
  })
})

describe('scales of stage 1', () => {
  const one = (marks: PanelSpec['marks'], scales: FigureSpec['scales'] = {}, extra: Partial<FigureSpec> = {}) =>
    resolveFigure(figureSpec({ figure: fig, scales, panels: [{ id: 'p', marks }], ...extra }))

  it('makes a band scale of category names, one tick per name, and bars reach zero', () => {
    const p = one([barMark({ at: ['a', 'b', 'c'], value: [1, 2, 3] })]).panels[0]
    expect(p?.x).toMatchObject({ kind: 'band', domain: [-0.5, 2.5], ticks: [0, 1, 2], tickLabels: ['a', 'b', 'c'] })
    expect(p?.y.domain[0]).toBe(0)
  })

  it('piles stacked bars, positive and negative apart, and sets grouped bars side by side', () => {
    const stacked = one([
      barMark({ at: ['a', 'b'], value: [1, -2], stack: 's' }),
      barMark({ at: ['a', 'b'], value: [2, -1], stack: 's' }),
    ]).panels[0]?.marks
    expect(stacked?.[1]).toMatchObject({ kind: 'rects', y0: [1, -2], y1: [3, -3] })
    const grouped = one([barMark({ at: ['a'], value: [1] }), barMark({ at: ['a'], value: [2] })]).panels[0]?.marks
    const [g0, g1] = [grouped?.[0], grouped?.[1]]
    if (g0?.kind !== 'rects' || g1?.kind !== 'rects') throw new Error('bars resolve to rectangles')
    expect(g0.x1[0]).toBeLessThanOrEqual(g1.x0[0] ?? Number.NaN)
  })

  it('leaves NaN and infinities out of a domain, and resolves an empty mark', () => {
    const y = one([lineMark({ y: [1, Number.NaN, Number.POSITIVE_INFINITY, 3] })]).panels[0]?.y
    expect(y?.domain.every(Number.isFinite)).toBe(true)
    expect(y?.domain[0]).toBeLessThanOrEqual(1)
    expect(y?.domain[1]).toBeGreaterThanOrEqual(3)
    expect(y?.domain[1]).toBeLessThan(10)
    const e = one([pointMark({ x: [], y: [] })]).panels[0]
    expect([...(e?.x.domain ?? []), ...(e?.y.domain ?? [])].every(Number.isFinite)).toBe(true)
  })

  it('takes a log domain from the positive values only', () => {
    const y = one([lineMark({ y: [-1, 0, 10, 100] })], { y: { kind: 'log' } }).panels[0]?.y
    expect(y?.domain[0]).toBeGreaterThan(0)
    expect(y?.domain[0]).toBeLessThanOrEqual(10)
    expect(y?.domain[1]).toBeGreaterThanOrEqual(100)
  })

  it('centres a diverging domain, sizes points by area over the range and gives each class one shape', () => {
    const r = one(
      [pointMark({ x: [0, 1, 2], y: [0, 1, 2], values: [-1, 0, 3], sizes: [1, 2, 3], shapes: ['u', 'v', 'u'] })],
      { colour: { kind: 'diverging' }, size: { kind: 'size', range: [4, 20] } },
    )
    const [lo = 0, hi = 0] =
      scaleDomains([
        figureSpec({
          figure: fig,
          scales: { colour: { kind: 'diverging' } },
          panels: [{ id: 'p', marks: [pointMark({ x: [0, 1], y: [0, 1], values: [-1, 3] })] }],
        }),
      ])['colour'] ?? []
    expect(lo).toBe(-hi)
    const m = r.panels[0]?.marks[0]
    if (m?.kind !== 'points') throw new Error('points')
    expect([m.sizes?.[0], m.sizes?.[2]]).toEqual([4, 20])
    expect((m.sizes?.[1] ?? 0) ** 2).toBeCloseTo((4 ** 2 + 20 ** 2) / 2, 9)
    expect(m.shapes?.[0]).toBe(m.shapes?.[2])
    expect(m.shapes?.[0]).not.toBe(m.shapes?.[1])
  })

  it('labels a time axis in months over a few months', () => {
    const x = one([lineMark({ x: [Date.UTC(2024, 0, 1), Date.UTC(2024, 3, 1)], y: [0, 1] })], { x: { kind: 'time' } })
      .panels[0]?.x
    expect(x?.tickLabels.length).toBeGreaterThan(1)
    for (const label of x?.tickLabels ?? []) expect(label).toMatch(/^\d{4}-\d{2}$/)
  })

  it('reserves room for a legend on the right or below, and keeps data aspect equal when asked', () => {
    const marks = [lineMark({ y: [0, 1], key: 'a' }), lineMark({ y: [1, 0], key: 'b' })]
    const top = one(marks).panels[0]?.rect
    const right = one(marks, {}, { legend: { position: 'right' } }).panels[0]?.rect
    const bottom = one(marks, {}, { legend: { position: 'bottom' } }).panels[0]?.rect
    expect((right?.x ?? 0) + (right?.width ?? 0)).toBeLessThan((top?.x ?? 0) + (top?.width ?? 0))
    expect((bottom?.y ?? 0) + (bottom?.height ?? 0)).toBeLessThan(fig.height - fig.padding.bottom)
    const r = resolveFigure(
      figureSpec({ figure: fig, panels: [{ id: 'p', aspect: 'equal', marks: [lineMark({ x: [0, 4], y: [0, 1] })] }] }),
    )
    const p = r.panels[0]
    if (p === undefined) throw new Error('panel')
    const unit = (a: typeof p.x, length: number): number => length / (a.domain[1] - a.domain[0])
    expect(unit(p.x, p.rect.width)).toBeCloseTo(unit(p.y, p.rect.height), 6)
  })

  it('puts secondary marks on a second y axis, and shares one colour bar between panels of one scale', () => {
    const p = one([lineMark({ y: [0, 1] }), lineMark({ y: [100, 200], secondary: true })]).panels[0]
    expect(p?.y.domain[1]).toBeLessThan(10)
    expect(p?.y2?.domain[1]).toBeGreaterThanOrEqual(200)
    const two = resolveFigure(
      figureSpec({
        figure: fig,
        panels: [
          {
            id: 'a',
            marks: [
              fieldMark({
                x: [0, 1],
                y: [0, 1],
                values: [
                  [0, 1],
                  [1, 2],
                ],
              }),
            ],
          },
          {
            id: 'b',
            col: 1,
            marks: [
              fieldMark({
                x: [0, 1],
                y: [0, 1],
                values: [
                  [2, 3],
                  [3, 4],
                ],
              }),
            ],
          },
        ],
      }),
    )
    expect(two.colourBars).toHaveLength(1)
    expect(two.colourBars[0]).toMatchObject({ min: 0, max: 4 })
    expect(two.colourBars[0]?.panel).toBeUndefined()
  })
})

describe('stage 2 axis and mark options', () => {
  const names = Array.from({ length: 40 }, (_, i) => `category ${i}`)
  const bars = (ticks: object): FigureSpec =>
    figureSpec({
      figure: fig,
      scales: { x: { kind: 'band', domain: names, ticks }, y: { kind: 'linear', domain: [0, 1] } },
      panels: [{ id: 'p', marks: [barMark({ at: names, value: names.map(() => 0.5), labels: true, labelSize: 9 })] }],
    })
  it('shows one category label in every n, or as few as keep them apart, in the tick font asked for', () => {
    const r = resolveFigure(bars({ every: 4, size: 8, weight: 'bold' }))
    expect(r.panels[0]?.x).toMatchObject({ every: 4, tickFont: { size: 8, weight: 'bold' } })
    const auto = resolveFigure(bars({ every: 'auto' })).panels[0]?.x.every ?? 1
    expect(auto).toBeGreaterThan(1)
    const labels = specToScene(r).children.filter((n) => n.kind === 'text' && n.text.startsWith('category'))
    expect(labels.map((n) => n.kind === 'text' && n.text)).toEqual(names.filter((_, i) => i % 4 === 0))
    expect(labels.every((n) => n.kind === 'text' && n.size === 8 && n.weight === 'bold')).toBe(true)
    const values = r.panels[0]?.marks.find((m) => m.kind === 'text')
    expect(values?.kind === 'text' && values.size).toBe(9)
  })

  it('reads a builder axis: ECharts intervals as every, fonts as the tick font', () => {
    expect(axisScale({ scale: 'category', ticks: { interval: 2, fontSize: 9, fontFamily: 'monospace' } })).toEqual({
      kind: 'band',
      ticks: { size: 9, family: 'monospace', every: 3 },
    })
    expect(axisScale({ ticks: { interval: 5, fontWeight: 600 } })).toEqual({
      kind: 'linear',
      ticks: { step: 5, weight: 600 },
    })
  })

  it('paints a field in cells and dims the values outside a selection', () => {
    const values = [
      [0, 1],
      [2, 3],
    ]
    const at = (selected?: readonly [number, number]): number[] => {
      const r = resolveFigure(
        figureSpec({
          figure: fig,
          scales: { colour: { kind: 'sequential', domain: [0, 3] } },
          panels: [
            {
              id: 'p',
              marks: [
                fieldMark({
                  x: [0, 1],
                  y: [0, 1],
                  values,
                  smooth: 'cells',
                  ...(selected === undefined ? {} : { selected }),
                }),
              ],
            },
          ],
        }),
      )
      const m = r.panels[0]?.marks[0]
      if (m?.kind !== 'image') throw new Error('no image')
      return [...m.pixels.rgba.slice(0, 4)]
    }
    const full = at()
    // The image's top row is the grid's last (row 0 at the bottom): its first pixel is the value 2.
    const dimmed = at([0, 1])
    expect(dimmed).not.toEqual(full)
    expect(at([0, 3])).toEqual(full)
  })
})

describe('a line on a log scale', () => {
  it('skips the points the scale cannot show and joins their neighbours, and still breaks at a value that is no number', () => {
    const r = resolveFigure(
      figureSpec({
        figure: fig,
        scales: { y: { kind: 'log' } },
        panels: [{ id: 'p', marks: [lineMark({ x: [1, 2, 3, 4, 5], y: [10, 0, 1, Number.NaN, -1] })] }],
      }),
    )
    const m = r.panels[0]?.marks[0]
    if (m?.kind !== 'line') throw new Error('no line')
    expect([m.x, m.y]).toEqual([
      [1, 3, 4],
      [10, 1, Number.NaN],
    ])
  })
})

describe('room for the names of a band y axis', () => {
  const spec = (names: readonly string[]): FigureSpec =>
    figureSpec({
      figure: fig,
      scales: { y: { kind: 'band', domain: names } },
      panels: [{ id: 'p', marks: [pointMark({ x: names.map((_, i) => i), y: names })] }],
    })

  it('moves the panel right when the names are wider than the padding, so they stay on the figure', () => {
    const short = resolveFigure(spec(['a', 'b']))
    const long = resolveFigure(spec(['Aberdeen (n = 24)', 'Bristol (n = 35)']))
    const s = short.panels[0]?.rect
    const l = long.panels[0]?.rect
    expect(s?.x).toBe(fig.padding.left)
    expect(l?.x ?? 0).toBeGreaterThan(fig.padding.left + 40)
    // The right edge stays where it was.
    expect((l?.x ?? 0) + (l?.width ?? 0)).toBe((s?.x ?? 0) + (s?.width ?? 0))
  })
})
