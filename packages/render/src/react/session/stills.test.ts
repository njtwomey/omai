import { dict } from 'omai-engine/space'
import { defineMethod, scalar, session, tensor } from 'omai-engine/trace'
import { describe, expect, it } from 'vitest'
import { figure } from '../../figure/figure.ts'
import { figureSpec, ruleMark } from '../../spec/spec.ts'
import { pageSvg } from './export.ts'
import { layoutParts, partsPage } from './stills.ts'

// A method that logs a loss and a two-element weight each step.
const count = defineMethod({
  name: 'count',
  config: dict({}),
  make: () => ({
    name: 'count',
    config: {},
    init: () => 0,
    step: (s: number, ctx: { log(path: string, value: unknown): void }) => {
      ctx.log('loss', 1 / (s + 1))
      ctx.log('w', [s, -s])
      return s + 1
    },
  }),
  contract: { loss: scalar(), w: tensor({ role: 'param' }) },
})

describe('layoutParts', () => {
  const s = session(count, { steps: 4, mode: 'eager', logs: 'all' })
  const fig = figure({ width: 200, height: 140, mode: 'dark' })
  const ctx = {
    sessions: [{ session: s }],
    head: 4,
    figure: fig,
    figures: {
      marker: ({ t }: { t: number }) => figureSpec({ figure: fig, panels: [{ id: 'p', marks: [ruleMark({ x: t })] }] }),
    },
  }

  it('draws every panel it can at the step, headless, the tape as what it holds', () => {
    const parts = layoutParts(
      [
        { kind: 'curves', paths: ['loss'] },
        { kind: 'series', path: 'w' },
        { kind: 'tensor', path: 'w' },
        { kind: 'figure', name: 'marker', title: 'marker' },
        { kind: 'tape' },
      ],
      ctx as never,
      2,
    )
    // The weight is logged as a summary: its series are drawn, the tensor panel (element by element) has nothing yet;
    // the tape panel draws the metrics and the weight's norm.
    expect(parts.map((p) => p.title)).toEqual(['loss', 'w', 'marker', 'metrics', '‖w‖'])
    expect(parts.every((p) => p.svg.startsWith('<svg') && p.width === 200)).toBe(true)
  })

  it('draws an inner session as its own layout over the inner run made for the step', () => {
    const inner = {
      count: { method: count, options: ({ t }: { t: number }) => ({ steps: t + 2, logs: 'all' as const }) },
    }
    const panel = {
      kind: 'inner' as const,
      name: 'count',
      title: 'inner',
      layout: [{ kind: 'curves' as const, paths: ['loss'] }],
    }
    const own = layoutParts([panel], { ...ctx, inner } as never, 2)
    expect(own.map((p) => p.title)).toEqual(['inner · loss'])
    // Following the outer cursor: one inner run made at the outer head, viewed at the outer step.
    const outer = layoutParts([{ ...panel, follow: 'outer' as const }], { ...ctx, inner } as never, 1)
    expect(outer).toHaveLength(1)
    expect(layoutParts([panel], ctx as never, 2)).toEqual([])
  })

  it('sets the parts in a page under their titles, framed by pageSvg', () => {
    const parts = layoutParts(
      [
        { kind: 'curves', paths: ['loss'] },
        { kind: 'series', path: 'w' },
      ],
      ctx as never,
      4,
    )
    const page = partsPage(parts, { mode: 'dark' })
    expect(page.width).toBe(16 + 2 * (200 + 16))
    const framed = pageSvg(page.svg, page.width, page.height, { mode: 'dark', title: 'A page' })
    expect(framed.svg).toContain('>loss</text>')
    expect(framed.svg).toContain('A page')
  })
})
