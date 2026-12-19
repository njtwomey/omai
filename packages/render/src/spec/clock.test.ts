import { dict } from 'omai-engine/space'
import { defineMethod, Log, metricSeries, scalar, session } from 'omai-engine/trace'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import { clockSteps, figureClock, holdStill, seriesUpTo, sessionClock } from './clock.ts'
import { scaleDomains } from './resolve.ts'
import { figureSpec, lineMark, ruleMark } from './spec.ts'

const fig = figure({ width: 320, height: 200 })

// A method that counts and logs the square of its count.
const squares = defineMethod({
  name: 'squares',
  config: dict({}),
  make: () => ({
    name: 'squares',
    config: {},
    init: () => 0,
    step: (s: number, ctx) => {
      ctx.log('sq', s * s)
      return s + 1
    },
  }),
  contract: { sq: scalar() },
})

describe('sessionClock', () => {
  it('plays a live session: the figure at t reads the tape and the state at t, and advancing adds steps', () => {
    const s = session(squares, { steps: 20, logs: { sq: Log() } })
    const clock = sessionClock(s, (v) => {
      const sq = seriesUpTo(metricSeries(v.run, 'sq'), v.t)
      return figureSpec({
        figure: fig,
        panels: [{ id: 'p', marks: [lineMark({ x: sq.steps, y: sq.values }), ruleMark({ y: v.state() })] }],
      })
    })
    expect(clock.end()).toBe(0)
    expect(clock.open?.()).toBe(true)
    clock.advance?.(5)
    expect(clock.end()).toBe(5)
    const early = clock.at(3)
    clock.advance?.(10)
    // The figure at a step does not depend on how far the run has gone since.
    expect(clock.at(3)).toEqual(early)
    expect(early.panels[0]?.marks[1]).toMatchObject({ kind: 'rule', y: 3 })
    expect(early.panels[0]?.marks[0]).toMatchObject({ kind: 'line', y: [0, 1, 4, 9] })
    clock.advance?.(100)
    expect([clock.end(), clock.open?.()]).toEqual([20, false])
  })
})

describe('holdStill', () => {
  const grow = figureClock(10, (t) =>
    figureSpec({ figure: fig, panels: [{ id: 'p', marks: [lineMark({ x: [0, t], y: [0, t * t] })] }] }),
  )

  it('gives every step the domains of the whole run', () => {
    const still = holdStill(grow)
    const at2 = scaleDomains(still.at(2))
    expect(scaleDomains(still.at(9))).toEqual(at2)
    expect(at2['y']?.[1]).toBeCloseTo(104)
    expect(scaleDomains(grow.at(2))['y']?.[1]).toBeCloseTo(4.16)
  })

  it('leaves a scale the spec fixes alone', () => {
    const fixed = figureClock(3, (t) =>
      figureSpec({
        figure: fig,
        scales: { y: { kind: 'linear', domain: [0, 1] } },
        panels: [{ id: 'p', marks: [lineMark({ x: [0, t], y: [0, t] })] }],
      }),
    )
    expect(holdStill(fixed).at(1).scales['y']).toEqual({ kind: 'linear', domain: [0, 1] })
  })
})

describe('steps and series', () => {
  it('walks a clock with a stride, the last step included', () => {
    expect(
      clockSteps(
        figureClock(7, () => figureSpec({ figure: fig, panels: [] })),
        3,
      ),
    ).toEqual([0, 3, 6, 7])
    expect(clockSteps(figureClock(-1, () => figureSpec({ figure: fig, panels: [] })))).toEqual([])
  })

  it('cuts a series at a step, between steps and outside the run', () => {
    const s = { steps: [0, 2, 4], values: [5, 6, 7] }
    expect(seriesUpTo(s, 3)).toEqual({ steps: [0, 2], values: [5, 6] })
    expect(seriesUpTo(s, -1)).toEqual({ steps: [], values: [] })
    expect(seriesUpTo(s, 9)).toEqual(s)
  })
})
