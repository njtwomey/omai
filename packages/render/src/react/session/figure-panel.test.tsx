import { scene } from 'omai-engine/scene'
import { dict, int } from 'omai-engine/space'
import { type Config, defineMethod, derived, Log, type Method, metricSeries, scalar, session } from 'omai-engine/trace'
import { renderToString } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { figure } from '../../figure/index.ts'
import { linkStore } from '../../figure/linking.ts'
import { linkHandlers } from '../../spec/links.ts'
import { resolveFigure } from '../../spec/resolve.ts'
import { figureSpec, lineMark, ruleMark } from '../../spec/spec.ts'
import { probeRequestsOf } from './export.ts'
import { facetCells } from './facets.ts'
import { drawableSpec, type FigureBuilder, panelFigureClock } from './figures.ts'
import { FROZEN_PANEL_KINDS, type GenericPanel, type Panel } from './layout.ts'
import { SessionPanels } from './SessionPanels.tsx'
import { type LiveSession, STILL_HANDLE } from './useSession.ts'

// A counter that logs its square, with a probe of the count times an argument.
interface State {
  readonly k: number
}
const count: Method<State, Config> = defineMethod<State, Config>({
  name: 'count',
  config: dict({ by: int(1, 3, { default: 1 }) }),
  make: (c) => ({
    name: 'count',
    config: { by: c['by'] as number },
    init: () => ({ k: 0 }),
    step: (s, ctx) => {
      const k = s.k + 1
      ctx.log('square', k * k)
      return { k }
    },
    done: (s) => (s.k >= 30 ? 'converged' : undefined),
  }),
  contract: {
    square: scalar(),
    times: derived<State>({
      description: 'the count times an argument',
      compute: (s, args) => s.k * Number((args as { by?: number } | undefined)?.by ?? 1),
    }),
  },
  defaults: { square: Log() },
})

function liveOf(steps: number): LiveSession<State, Config> {
  const s = session(count, { mode: 'eager', steps })
  return {
    session: s,
    madeWith: { config: s.config, seed: s.seed },
    version: 0,
    head: s.t,
    done: s.status !== undefined,
    computing: false,
    compute: () => undefined,
    halt: () => undefined,
    advance: () => undefined,
    lastMs: 0,
    stale: false,
    held: false,
    ...STILL_HANDLE,
    apply: () => s,
  }
}

// The square so far, with a rule at the step: a figure built from what the step shows.
const squares: FigureBuilder<State> = (v) => {
  const s = metricSeries(v.run, 'square')
  const upTo = s.steps.filter((step) => step <= v.t)
  return figureSpec({
    figure: v.figure,
    panels: [
      {
        id: 'p',
        title: `times ${String(v.probe('times', v.args ?? null))}`,
        marks: [lineMark({ x: upTo, y: s.values.slice(0, upTo.length), key: 'square' }), ruleMark({ x: v.t })],
      },
    ],
  })
}

describe('the generic figure panel', () => {
  it('builds the figure from what the step shows: the step, the tape, the state, probes and its arguments', () => {
    const live = liveOf(20)
    const clock = panelFigureClock(squares, { session: live.session, figure: figure(), args: { by: 3 } })
    expect(clock.end()).toBe(20)
    const at = clock.at(5)
    expect(at.kind).toBe('figure-spec')
    if (at.kind !== 'figure-spec') return
    expect(at.panels[0]?.title).toBe('times 15')
    expect(at.panels[0]?.marks[1]).toMatchObject({ kind: 'rule', x: 5 })
    // The same step twice gives the same figure.
    expect(clock.at(5)).toEqual(at)
  })

  it('holds the fitted scales over the run so far, and passes a clock of the page through', () => {
    const live = liveOf(20)
    const held = panelFigureClock(squares, { session: live.session, figure: figure(), hold: true }).at(2)
    const loose = panelFigureClock(squares, { session: live.session, figure: figure() }).at(2)
    if (held.kind !== 'figure-spec' || loose.kind !== 'figure-spec') throw new Error('not a spec')
    const y = (s: typeof held): readonly number[] => resolveFigure(s).panels[0]?.y.domain ?? []
    expect(y(held)[1]).toBeGreaterThan(400)
    expect(y(loose)[1]).toBeLessThan(10)
    const own = { start: 0, end: () => 3, at: () => scene(10, 10, []) }
    expect(panelFigureClock(own, { session: live.session, figure: figure() })).toBe(own)
  })

  it('sets a scene in a spec of the panel figure', () => {
    const spec = drawableSpec(scene(40, 20, []), figure({ width: 300, height: 200 }))
    expect(spec.scenes?.[0]?.scene.width).toBe(40)
    expect(spec.figure.width).toBe(300)
    expect(resolveFigure(spec).scenes).toHaveLength(1)
  })

  it('draws in the session panels, and says when the page registered no figure of the name', () => {
    const html = renderToString(
      <SessionPanels
        id="t"
        live={liveOf(10)}
        at={4}
        onScrub={() => undefined}
        figures={{ squares }}
        layout={[
          { kind: 'figure', name: 'squares', title: 'the squares' },
          { kind: 'figure', name: 'missing' },
        ]}
      />,
    )
    expect(html).toContain('the squares')
    expect(html).toContain('no figure named &#x27;missing&#x27;')
  })

  it('repeats over the values of an argument, and names what it reads for a tape file', () => {
    const panel = { kind: 'figure', name: 'squares', reads: [{ path: 'times', args: { by: 2 } }] } as const
    const cells = facetCells({ kind: 'multiples', panel, over: { by: 'args', key: 'by', values: [1, 2] } }, [''])
    expect(cells.map((c) => (c.panel as { args?: unknown }).args)).toEqual([{ by: 1 }, { by: 2 }])
    expect(probeRequestsOf([panel])).toEqual([{ path: 'times', args: { by: 2 } }])
  })

  it('freezes the panel kinds of one record or of model paths, and keeps the generic ones open', () => {
    const generic: GenericPanel['kind'][] = ['figure', 'curves', 'series', 'sweep', 'trajectory', 'tensor', 'probe']
    const frozen: readonly Panel['kind'][] = FROZEN_PANEL_KINDS
    expect(generic.some((k) => frozen.includes(k))).toBe(false)
    expect(frozen).toContain('rows')
    expect(frozen).toHaveLength(15)
  })
})

describe('seeking through a figure', () => {
  it('goes to the step the seek scale maps a value to', () => {
    const spec = figureSpec({
      figure: figure(),
      scales: { x: { kind: 'linear', domain: [0, 1] }, y: { kind: 'linear', domain: [0, 1] } },
      panels: [{ id: 'p', marks: [ruleMark({ x: 0.5 })] }],
    })
    const r = resolveFigure(spec)
    const rect = r.panels[0]?.rect ?? { x: 0, y: 0, width: 0, height: 0 }
    const link = linkStore()
    // A knob of 0.75 was set at step 12: the click there seeks to 12, not to the value rounded.
    linkHandlers(link, () => r, { seekScale: 'x', seekStep: (v) => (v > 0.6 ? 12 : undefined) }).click(
      rect.x + rect.width * 0.75,
      rect.y + rect.height / 2,
    )
    expect(link.get().step).toBe(12)
    linkHandlers(link, () => r, { seekScale: 'x', seekStep: () => undefined }).click(rect.x + 2, rect.y + 2)
    expect(link.get().step).toBe(12)
  })
})
