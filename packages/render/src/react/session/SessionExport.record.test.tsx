import { choice, dict } from 'omai-engine/space'
import { defineMethod, metricSeries, scalar, session } from 'omai-engine/trace'
import { act, type RefObject } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { figure } from '../../figure/figure.ts'
import { parseTape } from '../../producer/tape.ts'
import { figureClock } from '../../spec/clock.ts'
import { figureSpec, ruleMark } from '../../spec/spec.ts'
import { invoke, mountElement, resetGlobals } from '../_harness.tsx'
import { SessionExport } from './SessionExport.tsx'

// The page is not drawn here: a capture is a stub, and the moment the page has drawn is one the test lets pass.
const paint = vi.hoisted(() => ({ release: [] as (() => void)[] }))
const saved = vi.hoisted(() => ({ blobs: [] as string[], contents: [] as unknown[] }))
vi.mock('../_download.ts', () => ({
  nextPaint: () => new Promise<void>((resolve) => paint.release.push(resolve)),
  saveBlob: (content: unknown, _type: string, name: string) => {
    saved.blobs.push(name)
    saved.contents.push(content)
  },
  saveUrl: () => undefined,
}))
vi.mock('../FigureFrame.tsx', () => ({ figureSvg: () => '<svg xmlns="http://www.w3.org/2000/svg"/>' }))
vi.mock('../../svg/export.ts', async (original) => ({
  ...(await original<object>()),
  svgToPixels: async () => ({ width: 1, height: 1, rgba: new Uint8ClampedArray(4) }),
}))

afterEach(() => {
  resetGlobals()
  paint.release.length = 0
  saved.blobs.length = 0
  saved.contents.length = 0
})

// Lets the recorder run until it waits for the page to draw (or ends).
const letRun = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 5))
const draw = (): Promise<void> =>
  act(async () => {
    paint.release.shift()?.()
    await letRun()
  })

function setup(playing: boolean) {
  const order: string[] = []
  const live = {
    head: 2,
    playing,
    pause: () => order.push('pause'),
    play: () => order.push('play'),
    session: {},
  } as never
  const el = { offsetWidth: 10, offsetHeight: 10 } as unknown as HTMLElement
  const root = { current: el } as RefObject<HTMLElement | null>
  const onScrub = (t: number | null): number => order.push(`scrub ${t}`)
  const element = <SessionExport live={live} at={1} onScrub={onScrub} root={root} filename="p" />
  return { order, element }
}

const record = (m: Awaited<ReturnType<typeof mountElement>>) =>
  invoke(
    m.elements().find((e) => e.tag === 'button' && e.text === 'GIF'),
    'onClick',
  )

describe('SessionExport recording', () => {
  const start = async (playing: boolean) => {
    const { order, element } = setup(playing)
    const m = await mountElement(element, { browser: true })
    await invoke(
      m.elements().find((e) => e.props['aria-label'] === 'Export the page'),
      'onClick',
    )
    await record(m)
    return { order, m }
  }

  it('pauses playback while it records and restores the cursor and playing; it stops when the menu unmounts', async () => {
    const whole = await start(true)
    for (let i = 0; i < 3; i++) await draw()
    await act(letRun)
    expect(whole.order).toEqual(['pause', 'scrub 0', 'scrub 1', 'scrub 2', 'scrub 1', 'play'])
    expect(saved.blobs).toEqual(['p.gif'])
    await whole.m.unmount()

    // Unmounted part way: no more scrubbing, no cursor restore, no file.
    saved.blobs.length = 0
    paint.release.length = 0
    const cut = await start(false)
    await draw()
    await cut.m.unmount()
    for (let i = 0; i < 3; i++) await draw()
    expect(cut.order).toEqual(['pause', 'scrub 0', 'scrub 1'])
    expect(saved.blobs).toEqual([])
  })
})

describe('SessionExport from a page clock', () => {
  it('draws every frame from the clock, headless: no cursor moved, no pause, nothing waited for', async () => {
    const order: string[] = []
    const drawn: number[] = []
    const page = figureClock(2, (t) => {
      drawn.push(t)
      return figureSpec({
        figure: figure({ width: 60, height: 40 }),
        panels: [{ id: 'p', marks: [ruleMark({ x: t })] }],
      })
    })
    const live = { head: 2, playing: true, pause: () => order.push('pause'), play: () => order.push('play') } as never
    const root = { current: null } as RefObject<HTMLElement | null>
    const m = await mountElement(
      <SessionExport
        live={live}
        at={1}
        onScrub={(t) => order.push(`scrub ${t}`)}
        root={root}
        filename="c"
        page={page}
        title="A page"
      />,
      { browser: true },
    )
    await invoke(
      m.elements().find((e) => e.props['aria-label'] === 'Export the page'),
      'onClick',
    )
    await record(m)
    await act(letRun)
    expect(order).toEqual([])
    expect(drawn).toEqual([0, 1, 2])
    expect(saved.blobs).toEqual(['c.gif'])
    await m.unmount()
  })
})

describe('SessionExport saving a tape', () => {
  it('keeps NaN and the infinities of the run and of its configuration', async () => {
    const diverge = defineMethod({
      name: 'diverge',
      config: dict({ cap: choice([Number.POSITIVE_INFINITY]) }),
      make: () => ({
        name: 'diverge',
        config: {},
        init: () => 0,
        step: (s: number, ctx: { log(path: string, value: number): void }) => {
          ctx.log('loss', s === 0 ? 1 : Number.NaN)
          ctx.log('bound', Number.NEGATIVE_INFINITY)
          return s + 1
        },
      }),
      contract: { loss: scalar(), bound: scalar() },
    })
    const live = { head: 2, playing: false, session: session(diverge, { steps: 2, mode: 'eager', logs: 'all' }) }
    const root = { current: null } as RefObject<HTMLElement | null>
    const m = await mountElement(
      <SessionExport live={live as never} at={null} onScrub={() => undefined} root={root} filename="d" />,
      { browser: true },
    )
    await invoke(
      m.elements().find((e) => e.props['aria-label'] === 'Export the page'),
      'onClick',
    )
    await invoke(
      m.elements().find((e) => e.tag === 'button' && e.text === 'save JSON'),
      'onClick',
    )
    await act(letRun)
    expect(saved.blobs).toEqual(['d.tape.json'])
    const [back] = parseTape(saved.contents[0]).variants
    expect(back?.config).toEqual({ cap: Number.POSITIVE_INFINITY })
    const run = back?.run ?? { schema: 'omai.run/1' as const, events: [] }
    expect(metricSeries(run, 'loss').values).toEqual([1, Number.NaN])
    expect(metricSeries(run, 'bound').values).toEqual([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY])
    await m.unmount()
  })
})
