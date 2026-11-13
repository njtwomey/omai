// The knobs of the loop on the variational methods (gaps 4, 5, 6, 7 and 19 of the audit): the stopping rule, the limits that end
// a run as diverged, gradient clipping, warm-up, iterate averaging, restarts and the initial scale and start. Every knob at its
// default leaves the run as it was.
import { describe, expect, it } from 'vitest'
import { expectResumeEqual } from '../../../../testing/methods.ts'
import { normal } from '../../../dists/index.ts'
import { optimisers } from '../../../optim/index.ts'
import { completeOption } from '../../../space/index.ts'
import { item, toFlat, type Value } from '../../../tensor/index.ts'
import { Log, metricSeries, session } from '../../../trace/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { type SviState, sviSignals } from '../engines/svi.ts'
import { sviKnobs, sviMethod } from './svi-method.ts'
import { naturalGradientSviMethod } from './svi-natural-method.ts'

// m ~ N(0, 1) with five observations: the posterior is N(0.95, 0.22).
const model: Model = () => {
  const m = sample('m', normal(0, 1))
  plate('n', 5, () => observe('y', normal(m, 0.5), [1.2, 0.8, 1.1, 0.9, 1.0]))
}

const run = (config: Record<string, unknown>, steps = 150) => {
  const method = sviMethod(model)
  const s = session(method, {
    steps,
    mode: 'eager',
    seed: 3,
    config: { learningRate: 0.05, ...config },
    logs: { 'svi/elbo': Log() },
  })
  return { method, s }
}
const elbos = (config: Record<string, unknown>, steps?: number): readonly number[] =>
  metricSeries(run(config, steps).s.run(), 'svi/elbo').values

describe('the loop knobs of the variational methods', () => {
  it('offers them with the defaults that leave the run as it was', () => {
    const names = Object.keys(sviKnobs.spaces)
    for (const knob of [
      'patience',
      'minSteps',
      'window',
      'maxParam',
      'blowUp',
      'clipNorm',
      'warmup',
      'average',
      'restarts',
      'restartSteps',
      'restartPerturbation',
      'subsample',
      'initScale',
      'init',
    ])
      expect(names, knob).toContain(knob)
    const defaults = {
      tol: 0,
      patience: 3,
      minSteps: 100,
      window: 50,
      maxParam: 1e6,
      blowUp: 100,
      clipNorm: 0,
      warmup: 0,
      average: 0,
      restarts: 0,
      subsample: 0,
      initScale: 0.1,
      init: 'random',
    }
    expect(elbos(defaults)).toEqual(elbos({}))
  })

  it('stops with converged by the tolerance, waiting for its minimum number of steps', () => {
    const { s } = run({ tol: 1e-2 }, 2000)
    expect(s.status).toBe('converged')
    expect(s.t).toBeGreaterThanOrEqual(100)
    const late = run({ tol: 1e-2, minSteps: 700 }, 2000)
    expect(late.s.t).toBeGreaterThanOrEqual(700)
  })

  it('ends diverged, not with an exception, when the step size is far too large', () => {
    const { s } = run({ optimiser: completeOption(optimisers, { kind: 'sgd' }), learningRate: 1 }, 100)
    expect(s.status).toBe('diverged')
    expect(s.t).toBeLessThan(100)
  })

  it('clips the gradient, warms up and averages', () => {
    const slowStart = elbos({ warmup: 100 }, 20)
    const plain = elbos({}, 20)
    // Both start at the same point: the first estimate agrees, and the warm-up has moved the parameters less at the second.
    expect(slowStart[0]).toBe(plain[0])
    expect(slowStart[1]).not.toBe(plain[1])
    const plainGradient = { optimiser: completeOption(optimisers, { kind: 'sgd' }), learningRate: 0.02 }
    const clipped = run({ ...plainGradient, clipNorm: 1e-4 }, 30)
    const free = run(plainGradient, 30)
    const gap = (r: ReturnType<typeof run>) =>
      Math.abs(item(r.method.posterior?.(r.s.state, r.s.config)?.mean('m') as Value) - 0.95)
    expect(gap(clipped)).toBeGreaterThan(gap(free))
    const averaged = run({ average: 50, learningRate: 0.3 }, 300)
    const last = run({ learningRate: 0.3 }, 300)
    const mean = (r: ReturnType<typeof run>) => item(r.method.posterior?.(r.s.state, r.s.config)?.mean('m') as Value)
    expect(mean(averaged)).not.toBe(mean(last))
  })

  it('runs restarts, logs which start it is on and which won, and counts the pilots in the steps', () => {
    const method = sviMethod(model)
    const s = session(method, {
      steps: 100,
      mode: 'eager',
      seed: 3,
      config: { learningRate: 0.05, restarts: 3, restartSteps: 20 },
      logs: { 'svi/start': Log() },
    })
    const starts = metricSeries(s.run(), 'svi/start').values
    expect(starts).toHaveLength(100)
    expect(starts.slice(0, 20).every((v) => v === 0)).toBe(true)
    expect(starts.slice(20, 40).every((v) => v === 1)).toBe(true)
    // After the four pilots the one that won continues: one value to the end.
    const winner = starts[99]
    expect(starts.slice(80).every((v) => v === winner)).toBe(true)
    expect(sviSignals(s.state as never).restarts).toBe(3)
    expect(sviSignals(s.state as never).start).toBe(winner)
  })

  it('changes the start with the initial scale and an initialisation strategy', () => {
    const first = (config: Record<string, unknown>) => {
      const { s } = run(config, 1)
      return toFlat(
        (s.state as SviState).params.sites.flatMap((x) => (x.family === 'meanField' ? [x.scale] : []))[0] as Value,
      )[0]
    }
    expect(first({})).not.toBe(first({ initScale: 1 }))
    const loc = (config: Record<string, unknown>) => {
      const { s } = run(config, 1)
      return toFlat(
        (s.state as SviState).params.sites.flatMap((x) => (x.family === 'meanField' ? [x.loc] : []))[0] as Value,
      )[0]
    }
    // The prior is N(0, 1): its mean is 0, so the first location is within a step of 0, where the default start is uniform on (-2, 2).
    expect(Math.abs(loc({ init: 'mean' }) ?? 9)).toBeLessThan(0.06)
  })

  it('serialises a run with restarts, an average and a rollback and resumes it to the same result', () => {
    // At 20 the run is in the middle of a pilot, at 50 after the pilots.
    for (const at of [20, 50]) {
      expectResumeEqual(sviMethod(model), {
        config: { learningRate: 0.05, restarts: 2, restartSteps: 15, average: 20 },
        steps: 80,
        at,
      })
    }
  })
})

describe('the posterior of a method says how the run ended (gaps 4 and 6, through the signals of the driver)', () => {
  const status = (config: Record<string, unknown>, steps: number) => {
    const { method, s } = run(config, steps)
    const post = method.posterior?.(s.state, s.config)
    return { status: post?.status, reason: post?.diagnostics['statusReason'], session: s.status }
  }

  it('says completed once the ELBO has stopped rising, and stopped while it was still rising', () => {
    expect(status({}, 600)).toMatchObject({ status: 'completed', reason: expect.stringMatching(/no longer rising/) })
    const slow = status({ learningRate: 0.0005 }, 300)
    expect(slow.status).toBe('completed')
    const short = status({}, 20)
    expect(short).toMatchObject({
      status: 'stopped',
      reason: expect.stringMatching(/before the ELBO had stopped rising/),
    })
  })

  it('says diverged, with the reason the run gave, after a divergence', () => {
    const r = status({ optimiser: completeOption(optimisers, { kind: 'sgd' }), learningRate: 1 }, 100)
    expect(r.status).toBe('diverged')
    expect(r.session).toBe('diverged')
    expect(String(r.reason).length).toBeGreaterThan(10)
  })

  it('says converged when the stopping rule fired', () => {
    expect(status({ tol: 1e-2 }, 2000)).toMatchObject({ status: 'converged' })
  })
})

describe('the natural-gradient method reads the same stopping rule', () => {
  it('offers the tolerance with its patience, minimum steps and window', () => {
    const method = naturalGradientSviMethod(model)
    for (const knob of ['tol', 'patience', 'minSteps', 'window'])
      expect(Object.keys(method.config.spaces)).toContain(knob)
  })
})
