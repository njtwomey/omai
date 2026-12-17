/**
 * A study names its knobs and metrics in its type, so its channels are read by those names.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { choice, dict, int, real } from '../../space/index.ts'
import { type CountSteps, type Method, observedRun, type RealSteps, type Stepped } from '../../trace/index.ts'
import { knobsOf, sweep, sweepChannels, sweepMethod } from './sweep.ts'

type Knobs = {
  readonly a: number
  readonly flag: boolean
}

describe('a study', () => {
  const method = {} as Method<number, Knobs, 'loss'>
  const loose = {} as Method<number, Record<string, number>, string>
  const run = { maxSteps: 1 }

  it('names the knobs of a space and the metrics', () => {
    const spec = {
      method: loose,
      vary: dict({ a: real(0, 1), n: int(1, 5), solver: choice(['newton', 'lbfgs']), flag: choice([true, false]) }),
      metrics: ['loss', 'error'],
    } as const
    const out = observedRun(sweep(spec), sweepChannels(spec), 'all', run)
    expectTypeOf(out.observed['trial/a']).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed['trial/n']).toEqualTypeOf<CountSteps>()
    expectTypeOf(out.observed['trial/solver']).toEqualTypeOf<Stepped<readonly string[]>>()
    expectTypeOf(out.observed['trial/flag']).toEqualTypeOf<CountSteps>()
    expectTypeOf(out.observed['trial/loss']).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed['config/error/std']).toEqualTypeOf<RealSteps>()
    // @ts-expect-error not a knob of the study
    out.observed['trial/b']
    // @ts-expect-error not a metric of it
    out.observed['config/bias/mean']
    // @ts-expect-error computed by a session, not written by the run
    out.observed['sweep/best']
  })

  it('has no channel for a knob whose values are arrays or of mixed types', () => {
    const spec = { method: loose, vary: dict({ a: real(0, 1), mixed: choice([1, 'x']) }), metrics: ['loss'] } as const
    const table = sweepChannels(spec)
    expectTypeOf(table).toHaveProperty('trial/a')
    expectTypeOf(table).not.toHaveProperty('trial/mixed')
  })

  it('reads the knobs listed in configs by the types of the configuration', () => {
    const spec = { method, configs: [{ a: 1 }], metrics: ['loss'] } as const
    const out = observedRun(sweep(spec), sweepChannels(spec), 'all', run)
    expectTypeOf(out.observed['trial/a']).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed['trial/flag']).toEqualTypeOf<CountSteps>()
  })

  it('takes any knob name from a space whose names are not in its type', () => {
    const vary = knobsOf(loose, ['a'])
    const spec = { method: loose, vary, metrics: ['loss'] } as const
    const out = observedRun(sweep(spec), sweepChannels(spec), 'all', run)
    expectTypeOf(out.observed['trial/loss']).not.toBeAny()
  })

  it('checks the paths of its session by name', () => {
    const study = sweepMethod({ method: loose, vary: dict({ a: real(0, 1) }), metrics: ['loss'] })
    type Path = typeof study extends Method<infer _S, infer _C, infer K> ? K : never
    expectTypeOf<'trial/a'>().toExtend<Path>()
    expectTypeOf<'sweep/best'>().toExtend<Path>()
    expectTypeOf<'trial/b'>().not.toExtend<Path>()
  })
})
