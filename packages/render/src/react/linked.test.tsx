import { circle, scene } from 'omai-engine/scene'
import { Fragment } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { figure } from '../figure/figure.ts'
import { linkStore } from '../figure/linking.ts'
import { framesClock } from '../spec/clock.ts'
import { resolveFigure } from '../spec/resolve.ts'
import { figureSpec, pointMark } from '../spec/spec.ts'
import { type FoundElement, inAct, invoke, mountElement, resetGlobals } from './_harness.tsx'
import { Chart } from './Chart.tsx'
import { SceneView } from './SceneView.tsx'
import { SpecChart } from './spec/SpecChart.tsx'

interface FakeChart {
  readonly handlers: Map<string, Set<(e: unknown) => void>>
  readonly zr: Map<string, (e: unknown) => void>
  readonly actions: unknown[]
  readonly options: unknown[]
  disposed: boolean
}

// ECharts needs a canvas: stand in for it with instances that keep their handlers and the actions sent to them.
const made: FakeChart[] = []
vi.mock('./echarts.ts', () => ({
  loadEcharts: () => ({
    init: () => {
      const c: FakeChart = { handlers: new Map(), zr: new Map(), actions: [], options: [], disposed: false }
      made.push(c)
      return {
        setOption: (option: unknown) => c.options.push(option),
        getOption: () => ({ dataZoom: [{ startValue: 2, endValue: 5 }] }),
        on: (name: string, fn: (e: unknown) => void) =>
          c.handlers.set(name, (c.handlers.get(name) ?? new Set()).add(fn)),
        off: (name: string, fn: (e: unknown) => void) => c.handlers.get(name)?.delete(fn),
        dispatchAction: (action: unknown) => c.actions.push(action),
        getZr: () => ({ on: (name: string, fn: (e: unknown) => void) => c.zr.set(name, fn) }),
        dispose: () => {
          c.disposed = true
        },
        isDisposed: () => c.disposed,
        resize: () => undefined,
      }
    },
    connect: () => undefined,
    registerTheme: () => undefined,
  }),
}))

afterEach(() => {
  made.length = 0
  resetGlobals()
})

const fire = (c: FakeChart | undefined, name: string, e: unknown): Promise<void> =>
  inAct(() => {
    for (const fn of c?.handlers.get(name) ?? []) fn(e)
  })
const world = scene(100, 50, [circle(25, 25, 8, { id: 'a' }), circle(75, 25, 8, { id: 'b' })])
const node = (els: readonly FoundElement[], id: string): FoundElement | undefined =>
  els.find((e) => e.tag === 'circle' && e.props['data-node-id'] === id)
// A pointer event over a scene node, as SceneView reads it.
const lit = (els: readonly FoundElement[], id: string): boolean => {
  const s = node(els, id)?.props['stroke']
  return s !== undefined && s !== 'none'
}
const over = (id: string): object => ({ target: { closest: () => ({ getAttribute: () => id }) } })

describe('one link store for a chart, a scene and a figure spec', () => {
  it('hover in a chart reaches the scene, and hover in the scene reaches the chart', async () => {
    const link = linkStore()
    const m = await mountElement(
      <Fragment>
        <Chart option={{ series: [{ type: 'scatter', data: [] }] }} link={link} />
        <SceneView scene={world} link={link} />
      </Fragment>,
    )
    const chart = made[0]
    await fire(chart, 'mouseover', { name: 'b', dataIndex: 1 })
    expect(link.get().hover).toBe('b')
    expect(lit(m.elements(), 'b')).toBe(true)
    expect(lit(m.elements(), 'a')).toBe(false)
    const svg = m.elements().find((e) => e.tag === 'svg')
    await invoke(svg, 'onPointerMove', over('a'))
    expect(link.get().hover).toBe('a')
    expect(chart?.actions.at(-1)).toEqual({ type: 'highlight', name: 'a' })
    expect(lit(m.elements(), 'a')).toBe(true)
    await invoke(svg, 'onClick', over('a'))
    expect(link.get().selection).toEqual(['a'])
    await invoke(svg, 'onPointerLeave')
    expect(link.get().hover).toBeUndefined()
    expect(chart?.actions.at(-1)).toEqual({ type: 'downplay' })
    await fire(chart, 'datazoom', {})
    expect(link.get().zoom).toEqual([2, 5])
    await fire(chart, 'brushEnd', { areas: [{ coordRange: [1, 3] }] })
    expect(link.get().brush).toEqual({ x: [1, 3] })
    await m.unmount()
  })

  it('a figure spec writes the datum and the scene node under its pointer, and draws what others hover', async () => {
    const link = linkStore()
    const spec = figureSpec({
      figure: figure({ width: 600, height: 300 }),
      scales: { x: { kind: 'linear', domain: [0, 10] }, y: { kind: 'linear', domain: [0, 10] } },
      panels: [{ id: 'p', marks: [pointMark({ x: [2, 8], y: [5, 5], ids: ['a', 'b'] })] }],
      scenes: [{ id: 'w', col: 1, scene: world }],
    })
    const m = await mountElement(
      <Fragment>
        <SpecChart clock={framesClock(1, () => spec)} link={link} />
        <SceneView scene={world} link={link} />
      </Fragment>,
    )
    const chart = made[0]
    const r = resolveFigure(spec)
    const p = r.panels[0]
    const c = r.scenes[0]
    if (p === undefined || c === undefined) throw new Error('no panel or scene')
    // The pointer on the point 'b' of the panel: the scene view beside it marks its node 'b'.
    await inAct(() =>
      chart?.zr.get('mousemove')?.({ offsetX: p.rect.x + 0.8 * p.rect.width, offsetY: p.rect.y + p.rect.height / 2 }),
    )
    expect(link.get().hover).toBe('b')
    expect(lit(m.elements(), 'b')).toBe(true)
    // The pointer on the node 'a' of the figure's own scene cell.
    await inAct(() =>
      chart?.zr.get('mousemove')?.({ offsetX: c.box.x + 25 * c.scale, offsetY: c.box.y + 25 * c.scale }),
    )
    expect(link.get().hover).toBe('a')
    // A tooltip of the node under the pointer.
    expect(m.elements().find((e) => e.props['role'] === 'tooltip')?.text).toContain('a')
    // Hover from the scene view: the figure draws a ring round its point 'a' and marks its own scene's node.
    const before = chart?.options.length ?? 0
    const svg = m.elements().find((e) => e.tag === 'svg')
    await invoke(svg, 'onPointerMove', over('b'))
    expect(chart?.options.length).toBeGreaterThan(before)
    expect(JSON.stringify(chart?.options.at(-1))).toContain('data:image/svg+xml')
    await inAct(() => chart?.zr.get('globalout')?.({}))
    expect(link.get().pointer).toBeUndefined()
    await m.unmount()
  })
})
