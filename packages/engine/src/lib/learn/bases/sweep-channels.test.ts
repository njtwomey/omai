import { describe, expect, it } from 'vitest'
import { choice, dict, int, real, type SpaceValue } from '../../space/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { type Method, observedRun, runAlgorithm, scalar, session } from '../../trace/index.ts'
import { sweep, sweepChannels, sweepMethod, sweepTrials } from './sweep.ts'

type Knobs = { readonly a: number; readonly n: number; readonly solver: string; readonly flag: boolean }

const bowl: Method<number, Knobs, 'loss'> = {
  name: 'bowl',
  config: dict({
    a: real(0, 1, { default: 0.5 }),
    n: int(1, 3, { default: 1 }),
    solver: choice(['newton', 'lbfgs']),
    flag: choice([true, false]),
  }),
  make: (c) => ({
    name: 'bowl',
    config: {},
    init: () => 0,
    step: (s, ctx) => {
      ctx.log('loss', (c.a - 0.3) ** 2)
      return s + 1
    },
    done: (s) => (s >= 1 ? 'completed' : undefined),
    serialise: (s) => s,
    deserialise: (j) => j as number,
  }),
  contract: { loss: scalar() },
}

const spec = () => ({
  method: bowl,
  vary: dict({ a: real(0, 1), n: int(1, 2), solver: choice(['newton', 'lbfgs']), flag: choice([true, false]) }),
  points: 2,
  repeats: 2,
  metrics: ['loss'] as const,
})

const knobOf = (values: SpaceValue, name: keyof Knobs): unknown => (values as Readonly<Record<string, unknown>>)[name]

describe('sweepChannels', () => {
  it('reads every knob and metric of a plain run', () => {
    const s = spec()
    const steps = sweepTrials(s)
    const run = observedRun(sweep(s), sweepChannels(s), 'all', { maxSteps: steps })
    const { observed, state } = run
    expect(toFlat(observed['trial/a'].values)).toEqual(state.trials.map((t) => knobOf(t.values, 'a')))
    expect(toFlat(observed['trial/n'].values)).toEqual(state.trials.map((t) => knobOf(t.values, 'n')))
    expect(observed['trial/solver'].values).toEqual(state.trials.map((t) => knobOf(t.values, 'solver')))
    expect(toFlat(observed['trial/flag'].values)).toEqual(state.trials.map((t) => (knobOf(t.values, 'flag') ? 1 : 0)))
    expect(toFlat(observed['trial/loss'].values)).toEqual(state.trials.map((t) => t.metrics['loss']))
    expect(toFlat(observed['config/loss/mean'].values).length).toBe(steps)
    expect(toFlat(observed['trial/best'].values).length).toBe(steps)
  })

  it('writes the same numbers with and without them', () => {
    const s = spec()
    const bare = runAlgorithm(sweep(s), { maxSteps: sweepTrials(s), seed: 3 })
    const chosen = observedRun(sweep(s), sweepChannels(s), { 'trial/a': true }, { maxSteps: sweepTrials(s), seed: 3 })
    expect(chosen.state.trials).toEqual(bare.state.trials)
  })

  it('reads the knobs of configs, in a plain run and on a session’s tape alike', () => {
    const s = { method: bowl, configs: [{ a: 0.1 }, { a: 0.9 }], metrics: ['loss'] as const }
    const run = observedRun(sweep(s), sweepChannels(s), 'all', { maxSteps: 2 })
    expect(toFlat(run.observed['trial/a'].values)).toEqual([0.1, 0.9])
    const driven = session(sweepMethod(s), { mode: 'eager', logs: 'all', seed: 0 })
    const tape = driven.run()
    expect(tape.events.filter((e) => e.type === 'metric' && e.name === 'trial/a')).toHaveLength(2)
  })
})
