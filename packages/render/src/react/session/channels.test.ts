import type { Run } from 'omai-engine/trace'
import { describe, expect, it } from 'vitest'
import { figure } from '../../figure/index.ts'
import { resolveFigure } from '../../spec/resolve.ts'
import type { FigureSpec, Mark } from '../../spec/spec.ts'
import {
  curvesSeek,
  curvesSpec,
  intervalStripSpec,
  seriesSeek,
  seriesSpec,
  sweepSpec,
  tensorSpec,
  trajectorySpec,
} from './channels.ts'
import { hasFamily, logAxes } from './families.ts'

// A run of one metric (and a few more) logged at steps 1 to 4.
const metric = (name: string, values: number[]): Run['events'] =>
  values.map((value, i) => ({ type: 'metric' as const, runId: 'r', step: i + 1, name, value }))
const tensor = (name: string, rows: number[][]): Run['events'] =>
  rows.map((values, i) => ({
    type: 'tensor' as const,
    runId: 'r',
    step: i + 1,
    name,
    role: 'param' as const,
    shape: [values.length],
    values,
  }))
const run = (loss: number[], extra: Run['events'] = []): Run => ({
  schema: 'omai.run/1',
  events: [...metric('loss', loss), ...extra],
})
const view = { t: 2, mode: 'dark' as const, figure: figure({ width: 300, height: 200 }) }
const marks = (spec: FigureSpec): readonly Mark[] => spec.panels[0]?.marks ?? []
const keys = (spec: FigureSpec): (string | undefined)[] => marks(spec).map((m) => m.key)
const legend = (spec: FigureSpec): string[] => resolveFigure(spec).legend.entries.map((e) => e.label)

describe('curve families', () => {
  it('knows when a panel asks for a family', () => {
    expect(hasFamily({})).toBe(false)
    expect(hasFamily({ log: 'y' })).toBe(true)
    expect(hasFamily({ bands: [] })).toBe(false)
    expect(logAxes('xy')).toEqual({ x: true, y: true })
    expect(logAxes(undefined)).toEqual({ x: false, y: false })
  })

  it('draws many runs faint with their mean in bold', () => {
    const runs = [
      { label: 'a', run: run([4, 3, 2, 1]) },
      { label: 'b', run: run([2, 3, 4, 5]) },
    ]
    const spec = curvesSpec(runs, ['loss'], { runs: true }, view)
    const lines = marks(spec).filter((m) => m.kind === 'line')
    expect(lines.map((m) => m.key)).toEqual([undefined, undefined, 'mean'])
    expect(lines[2]?.kind === 'line' && lines[2].y).toEqual([3, 3, 3, 3])
    expect(legend(spec)).toEqual(['mean'])
  })

  it('keeps one colour per variant when the runs are not repeats, and marks the viewed step', () => {
    const runs = [
      { label: 'a', run: run([4, 3, 2, 1]) },
      { label: 'b', run: run([2, 3, 4, 5]) },
    ]
    const spec = curvesSpec(runs, ['loss'], {}, view)
    expect(keys(spec)).toEqual(['a', 'b', undefined])
    expect(marks(spec).map((m) => m.colour)).toEqual(['tab0', 'tab1', 'muted'])
    expect(marks(spec)[2]).toMatchObject({ kind: 'rule', x: 2 })
  })

  it('adds bands beneath, a truth line, slopes and event marks over the curves', () => {
    const r: Run = {
      schema: 'omai.run/1',
      events: [
        ...metric('loss', [4, 3, 2, 1]),
        ...metric('lo', [3, 2, 1, 0.5]),
        ...metric('hi', [5, 4, 3, 2]),
        ...metric('alarm', [0, 0, 1, 0]),
      ],
    }
    const spec = curvesSpec(
      [{ label: '', run: r }],
      ['loss'],
      {
        bands: [{ path: 'loss', lower: 'lo', upper: 'hi' }],
        truth: { value: 2, label: 'truth' },
        slopes: [{ slope: -1 }],
        events: [{ path: 'alarm', label: 'alarm' }],
        log: 'xy',
      },
      view,
    )
    expect(marks(spec).map((m) => m.kind)).toEqual(['band', 'line', 'rule', 'line', 'rule', 'rule'])
    expect(keys(spec)).toEqual([undefined, 'loss', 'truth', 'slope -1', 'alarm', undefined])
    // The alarm fired at step 3 only.
    expect(marks(spec)[4]).toMatchObject({ kind: 'rule', x: 3 })
    expect(spec.scales['x']?.kind).toBe('log')
    expect(spec.scales['y']?.kind).toBe('log')
  })

  it('leaves non-positive points off log axes and anchors a slope at the first positive point', () => {
    const spec = curvesSpec([{ label: '', run: run([1, 0, 2, 3]) }], ['loss'], { log: 'y' }, view)
    expect(marks(spec)[0]?.kind === 'line' && marks(spec)[0]).toMatchObject({ x: [1, 3, 4], y: [1, 2, 3] })
    const sloped = curvesSpec([{ label: '', run: run([8, 4, 2, 1]) }], ['loss'], { slopes: [{ slope: -2 }] }, view)
    const slope = marks(sloped).find((m) => m.key === 'slope -2')
    expect(slope?.kind === 'line' && slope.y).toEqual([8, 8 * 4 ** -2])
  })

  it('seeks the nearest recorded step', () => {
    const seek = curvesSeek([{ label: '', run: run([4, 3, 2, 1]) }], ['loss'])
    expect(seek(2.4)).toBe(2)
    expect(seek(9)).toBe(4)
  })
})

describe('sweeps', () => {
  const knob = metric('lr', [0.1, 0.2, 0.3, 0.4])
  const trials = { label: '', run: run([4, 3, 2, 1], knob) }
  const panel = { kind: 'sweep' as const, path: 'loss', over: 'lr' }

  it('draws the trials so far, those ahead faint and the viewed one ringed', () => {
    const spec = sweepSpec([trials], panel, view)
    const points = marks(spec).filter((m) => m.kind === 'points')
    expect(points.map((m) => (m.kind === 'points' ? m.x : []))).toEqual([[0.1, 0.2], [0.3, 0.4], [0.2]])
    expect(points[1]?.kind === 'points' && points[1].opacity).toBe(0.2)
    expect(points[2]?.kind === 'points' && points[2].hollow).toBe(true)
  })

  it('counts the covered and the missed in the interval strip, and fades those ahead', () => {
    const input = { steps: [1, 2, 3, 4], centre: [1, 2, 3, 4], lower: [0, 1, 2.9, 3], upper: [2, 3, 4, 5], truth: 1.5 }
    const spec = intervalStripSpec({ ...input, t: 3 }, view)
    // Trials 1 and 2 cover 1.5, trial 3 misses (lower 2.9), trial 4 is ahead.
    expect(keys(spec).slice(0, 4)).toEqual(['covered 2', 'missed 1', undefined, 'truth'])
    const perTrial = intervalStripSpec({ ...input, truth: [2, 2, 2, 2], t: 4 }, view)
    expect(marks(perTrial).some((m) => m.kind === 'points' && m.key === 'truth')).toBe(true)
  })
})

describe('series, trajectories and tensors', () => {
  const r: Run = {
    schema: 'omai.run/1',
    events: tensor('w', [
      [0, 1],
      [1, 2],
      [2, 3],
    ]),
  }

  it('draws each element against the step with the viewed step ruled, and seeks the nearest step', () => {
    const spec = seriesSpec(r, { kind: 'series', path: 'w' }, view)
    expect(keys(spec)).toEqual(['w[0]', 'w[1]', undefined])
    expect(marks(spec)[2]).toMatchObject({ kind: 'rule', x: 2 })
    expect(seriesSeek(r, { kind: 'series', path: 'w' })(2.8)).toBe(3)
  })

  it('draws a path in the plane up to the step with a dot at its head', () => {
    const spec = trajectorySpec(r, { kind: 'trajectory', paths: ['w'] }, view)
    expect(marks(spec).map((m) => m.kind)).toEqual(['line', 'points'])
    expect(marks(spec)[0]?.kind === 'line' && marks(spec)[0]).toMatchObject({ x: [0, 1], y: [1, 2] })
    const over = trajectorySpec(r, { kind: 'trajectory', paths: ['w'] }, view, {
      x: [0, 1],
      y: [0, 1],
      values: [
        [0, 1],
        [1, 2],
      ],
    })
    expect(marks(over)[0]?.kind).toBe('contours')
  })

  it('draws a tensor as written cells, row 0 at the top', () => {
    const spec = tensorSpec(r, { kind: 'tensor', path: 'w' }, view)
    expect(marks(spec ?? ({ panels: [] } as unknown as FigureSpec))[0]?.kind).toBe('rects')
    expect(spec?.scales['y']).toMatchObject({ reverse: true, domain: ['0'] })
    expect(tensorSpec(r, { kind: 'tensor', path: 'missing' }, view)).toBeUndefined()
  })

  it('draws a marked tensor as labelled cells with its own marks and the probed ones over them', () => {
    const panel = { kind: 'tensor' as const, path: 'w', colLabels: ['a', 'b'], marks: [{ col: 0 }] }
    const spec = tensorSpec(r, panel, view, [{ colEdge: 1 }])
    expect(marks(spec ?? ({ panels: [] } as unknown as FigureSpec)).map((m) => m.kind)).toEqual([
      'rects',
      'line',
      'line',
    ])
    expect(spec?.scales['x']).toMatchObject({ domain: ['a', 'b'] })
  })
})
