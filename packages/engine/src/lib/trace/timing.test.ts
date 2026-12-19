import { describe, expect, expectTypeOf, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { dict } from '../space/index.ts'
import { mul, sum, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import { readChannel, standardChannels, timingOf } from './channels.ts'
import { Log, scalar } from './contract.ts'
import { exportRun, parseRun } from './replay.ts'
import { defineMethod, session } from './session.ts'
import { spans, steps, type TimingSpan } from './timing.ts'

/** A clock that advances by one at each reading, and counts its readings. */
function counting(): { readonly clock: () => number; readonly reads: () => number } {
  let now = 0
  return { clock: () => now++, reads: () => now }
}

/** Counts to `limit`, timing a finer part of each step. */
const count = (limit: number, run: string[] = []) =>
  defineMethod({
    name: 'count',
    config: dict({}),
    make: () => ({
      name: 'count',
      config: {},
      init: () => 0,
      step: (s: number, ctx) => {
        const next = ctx.span('add', () => s + 1)
        run.push(`step ${s}`)
        ctx.log('n', next)
        return next
      },
      done: (s: number) => (s >= limit ? 'converged' : undefined),
      conclude: () => {},
    }),
    contract: { n: scalar() },
  })

const taken = (s: { run(): Parameters<typeof readChannel>[0] }): readonly TimingSpan[] =>
  readChannel(s.run(), standardChannels, 'timing').values

describe('timing', () => {
  it('records init, each step with what it timed inside, conclude and the whole fit', () => {
    const { clock } = counting()
    const s = session(count(2), { mode: 'eager', logs: { n: Log() }, timing: { clock } })
    expect(taken(s).map((t) => t.label)).toEqual(['init', 'add', 'step', 'add', 'step', 'conclude', 'fit'])
    expect(taken(s)[0]).toEqual({ label: 'init', start: 0, duration: 1 })
    // `add` lies inside its `step`.
    const [, add, step] = taken(s) as [TimingSpan, TimingSpan, TimingSpan]
    expect(add.start).toBeGreaterThan(step.start)
    expect(add.start + add.duration).toBeLessThan(step.start + step.duration)
    expect(readChannel(parseRun(exportRun(s.run())), standardChannels, 'timing').values).toEqual(taken(s))
  })

  it('reads no clock and records nothing when it is not switched on', () => {
    const s = session(count(2), { mode: 'eager', logs: 'all' })
    expect(s.run().events.filter((e) => e.type === 'message')).toEqual([])
    expect(s.state).toBe(2)
  })

  it('is recorded whatever the logs, and changes nothing else on the tape', () => {
    for (const logs of ['off', 'defaults', 'all', { n: Log() }] as const) {
      const { clock } = counting()
      const plain = session(count(3), { mode: 'eager', logs })
      const timed = session(count(3), { mode: 'eager', logs, timing: { clock } })
      expect(taken(timed).filter((t) => t.label === 'step')).toHaveLength(3)
      const others = (run: ReturnType<typeof timed.run>): unknown[] =>
        run.events.filter((e) => e.type !== 'run' && !(e.type === 'message' && e.kind === 'timing'))
      expect(others(timed.run()), JSON.stringify(logs)).toEqual(others(plain.run()))
    }
  })

  it('thins the steps as every says, keeping the whole, and reads the clock only for what it keeps', () => {
    const counter = counting()
    const s = session(count(6), { mode: 'eager', logs: 'off', timing: { clock: counter.clock, every: 3 } })
    const steps_ = s
      .run()
      .events.flatMap((e) => (e.type === 'message' ? [[e.step, (e.payload as TimingSpan).label]] : []))
    expect(steps_).toEqual([
      [0, 'init'],
      [0, 'add'],
      [0, 'step'],
      [3, 'add'],
      [3, 'step'],
      [6, 'conclude'],
      [6, 'fit'],
    ])
    // Two readings for each record, and one start shared by `init` and the whole fit.
    expect(counter.reads()).toBe(2 * 7 - 1)
  })

  it('needs a clock', () => {
    expect(() => timingOf({ timing: true } as never, 'model')).toThrow('timing needs a clock')
    expect(() => timingOf({ timing: {} } as never, 'model')).toThrow('timing needs a clock')
    expect(timingOf({ timing: false }, 'model')).toBeUndefined()
  })

  it('times a step of a chain once, when it is first computed', () => {
    const { clock } = counting()
    const out: TimingSpan[] = []
    const step = steps(spans(clock, (s) => out.push(s)))
    let runs = 0
    const inner = step('inner', () => ++runs)
    const outer = step('outer', () => inner() + step.span('fine', () => inner()))
    expect([outer(), outer(), inner()]).toEqual([2, 2, 1])
    expect(out.map((s) => s.label)).toEqual(['inner', 'fine', 'outer'])
    expect(runs).toBe(1)
  })
})

describe('steps of the tensor operations', () => {
  it('hold the tensor the operations return', () => {
    const doubled = steps()('doubled', () => mul(tensor([1, 2]), 2))
    expectTypeOf(doubled().kind).toEqualTypeOf<'tensor'>()
    expect(toFlat(doubled())).toEqual([2, 4])
  })

  it('keep a traced value under a transformation, so a derivative goes through a chain', () => {
    const through = (x: Value) => sum(steps()('doubled', () => mul(x, 2))())
    expect(toFlat(grad(through)(tensor([1, 3])) as Value)).toEqual([2, 2])
  })
})
