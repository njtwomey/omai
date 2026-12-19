import { scene, sceneTimeline } from 'omai-engine/scene'
import { dict } from 'omai-engine/space'
import { defineMethod, Log, metricSeries, scalar, session } from 'omai-engine/trace'
import { describe, expect, it } from 'vitest'
import { figure } from '../figure/figure.ts'
import {
  clockOfClocks,
  clockSteps,
  figureClock,
  framesClock,
  holdStill,
  mapClock,
  seriesUpTo,
  sessionClock,
  spanRates,
  timelineClock,
} from './clock.ts'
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

// A second method, of another kind: it halves a value and logs it.
const halves = defineMethod({
  name: 'halves',
  config: dict({}),
  make: () => ({
    name: 'halves',
    config: {},
    init: () => 1024,
    step: (s: number, ctx) => {
      ctx.log('half', s / 2)
      return s / 2
    },
  }),
  contract: { half: scalar() },
})

describe('sessionClock: seek and fork through the session', () => {
  it('seeks with stateAt and forks with the session, the fork starting where it branched', () => {
    const s = session(squares, { steps: 20, logs: { sq: Log() } })
    const clock = sessionClock(s, (v) => v.state())
    clock.advance?.(8)
    expect([clock.at(3), clock.at(8)]).toEqual([3, 8])
    const branch = clock.fork(4)
    expect([branch.start, branch.end(), branch.at(4), branch.open?.()]).toEqual([4, 4, 4, true])
    branch.advance?.(3)
    expect([branch.end(), branch.at(7)]).toEqual([7, 7])
    // The parent is untouched by its branch.
    expect([clock.end(), clock.at(8)]).toEqual([8, 8])
    const edited = clock.fork(2, { edit: (x) => x + 100 })
    edited.advance?.(1)
    expect([edited.at(2), edited.at(3)]).toEqual([102, 103])
  })
})

describe('clocks of other figures', () => {
  it('walks precomputed frames, a timeline, and a clock made from another', () => {
    const frames = framesClock(3, (i) => `f${i}`)
    expect([frames.start, frames.end(), frames.at(2), frames.open]).toEqual([0, 2, 'f2', undefined])
    const tl = timelineClock(sceneTimeline([scene(1, 1, []), scene(2, 2, [])]))
    expect([tl.end(), tl.at(1).kind]).toEqual([1, 'scene'])
    const mapped = mapClock(frames, (f, t) => `${f}@${t}`)
    expect([mapped.end(), mapped.at(1)]).toEqual([2, 'f1@1'])
  })
})

describe('clockOfClocks', () => {
  it('plays two different methods on one axis, live, without changing the frames already shown', () => {
    const a = session(squares, { steps: 30, logs: { sq: Log() } })
    const b = session(halves, { steps: 6, logs: { half: Log() } })
    const joint = clockOfClocks(
      {
        squares: sessionClock(a, (v) => v.state()),
        halves: sessionClock(b, (v) => v.state()),
      },
      { rates: { halves: 5 } },
    )
    expect([joint.end(), joint.open?.()]).toEqual([0, true])
    joint.advance?.(9)
    // Each open run is computed as far as the joint step needs: squares to 9, halves to step 1 (joint steps 5 to 9).
    expect([a.t, b.t, joint.end()]).toEqual([9, 1, 9])
    const shown = [0, 4, 5, 9].map((t) => joint.at(t))
    expect(shown).toEqual([
      { squares: 0, halves: 1024 },
      { squares: 4, halves: 1024 },
      { squares: 5, halves: 512 },
      { squares: 9, halves: 512 },
    ])
    joint.advance?.(100)
    // Appending steps leaves every frame already there as it was.
    expect([0, 4, 5, 9].map((t) => joint.at(t))).toEqual(shown)
    // halves ends at step 6 (joint 30 to 34); squares at 30: the joint axis runs to the longer, the shorter held.
    expect([a.t, b.t, joint.open?.(), joint.end()]).toEqual([30, 6, false, 34])
    expect(joint.at(34)).toEqual({ squares: 30, halves: 16 })
    expect([joint.local('halves', 12), joint.local('squares', 33)]).toEqual([2, 30])
    // One clock on the joint axis, for a figure of its own.
    const part = joint.part('halves')
    expect([part.end(), part.at(26)]).toEqual([34, 32])
  })

  it('spans runs of different lengths over the longest', () => {
    const rates = spanRates({ long: 100, short: 10 })
    expect(rates).toEqual({ long: 1, short: 10 })
    const joint = clockOfClocks({ long: framesClock(100, (i) => i), short: framesClock(10, (i) => i) }, { rates })
    expect([joint.end(), joint.at(99), joint.at(50)]).toEqual([99, { long: 99, short: 9 }, { long: 50, short: 5 }])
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
