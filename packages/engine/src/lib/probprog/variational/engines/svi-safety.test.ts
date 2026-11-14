import { describe, expect, it } from 'vitest'
import { bernoulli, normal } from '../../../dists/index.ts'
import { adam, sgd } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import { mul, type Tensor, tensor, toFlat } from '../../../tensor/index.ts'
import { runAlgorithm } from '../../../trace/index.ts'
import { analyse } from '../../analysis.ts'
import { benchmarkModel } from '../../models/index.ts'
import { type Model, observe, param, plate, sample } from '../../primitives.ts'
import { type ElboEstimator, traceElbo } from '../estimators/elbo.ts'
import { autoMultivariateNormal } from '../guides/guides.ts'
import { sviMethod } from '../methods/svi-method.ts'
import { finalElbo, svi, sviAlgorithm, sviGuideParams, sviParams, sviSignals } from './svi.ts'

// A normal mean with five observations: a posterior of mean about 0.95 and sd about 0.22.
const toy: Model = () => {
  const m = sample('m', normal(0, 1))
  plate('n', 5, () => observe('y', normal(m, 0.5), [1.2, 0.8, 1.1, 0.9, 1.0]))
}

// The same, far from the prior: the ELBO has a long way to climb, so a small step size leaves it climbing.
const far: Model = () => {
  const m = sample('m', normal(0, 30))
  plate('n', 5, () => observe('y', normal(m, 1), [20.2, 19.8, 20.1, 19.9, 20.0]))
}

/** An estimator that behaves as `traceElbo` and then misbehaves from its `at`-th call on. */
function misbehaving(
  at: number,
  how: (r: ReturnType<ElboEstimator['estimate']>) => ReturnType<ElboEstimator['estimate']>,
) {
  const inner: ElboEstimator = traceElbo({ numParticles: 2 })
  let calls = 0
  const estimator: ElboEstimator = {
    name: 'misbehaving',
    init: () => inner.init(),
    estimate: (k, m, g, d, p, s) => {
      calls += 1
      const r = inner.estimate(k, m, g, d, p, s)
      return calls >= at ? how(r) : r
    },
  }
  return estimator
}

const finite = (params: Record<string, Tensor>): boolean =>
  Object.values(params).every((v) => toFlat(v).every((x) => Number.isFinite(x)))

describe('svi: a run that goes wrong ends diverged, it does not throw (gap 4)', () => {
  it('reports a plain-gradient run that explodes as diverged, with finite parameters', () => {
    // SGD at a step size far beyond the stable one drives a scale to zero; this used to throw 'normal: scale must be positive'.
    const r = svi(toy, undefined, { key: key(0), numSteps: 100, optimiser: sgd({ learningRate: 2 }) })
    expect(r.status).toBe('diverged')
    expect(r.reason).toBe('diverged')
    expect(r.failure).not.toBeNull()
    expect(r.steps).toBeLessThan(100)
    expect(finite(r.params)).toBe(true)
    expect(r.elbos.every(Number.isFinite)).toBe(true)
  })

  it('catches an estimator that throws once the run has started and rolls back', () => {
    const r = svi(toy, undefined, {
      key: key(1),
      numSteps: 50,
      elbo: misbehaving(6, () => {
        throw new Error('normal: scale must be positive (got 0)')
      }),
    })
    expect(r.status).toBe('diverged')
    expect(r.failure).toContain('scale must be positive')
    // Five estimates were healthy; the sixth, which threw, is the step that ended the run.
    expect(r.steps).toBe(6)
    expect(finite(r.params)).toBe(true)
  })

  it('still throws when the very first evaluation fails: that is a broken model, not a divergence', () => {
    expect(() =>
      svi(toy, undefined, {
        key: key(1),
        numSteps: 5,
        elbo: misbehaving(1, () => {
          throw new Error('shape mismatch')
        }),
      }),
    ).toThrow('shape mismatch')
  })

  it('calls an ELBO that falls far below its recent median a blow-up', () => {
    const r = svi(toy, undefined, {
      key: key(2),
      numSteps: 200,
      elbo: misbehaving(40, (e) => ({ ...e, elbo: e.elbo - 1e8 })),
    })
    expect(r.status).toBe('diverged')
    expect(r.failure).toContain('far below')
    expect(r.steps).toBeLessThan(45)
    // The parameters are those of the last healthy step: the ELBO there is still a number of the ordinary size.
    expect(finite(r.params)).toBe(true)
    expect(Math.abs(r.elbos[r.elbos.length - 1] ?? Number.NaN)).toBeLessThan(100)
  })

  it('does not call a fall of the ordinary size a blow-up, and a rise is never one', () => {
    const r = svi(toy, undefined, {
      key: key(2),
      numSteps: 120,
      elbo: misbehaving(40, (e) => ({ ...e, elbo: e.elbo + 1e8 })),
    })
    expect(r.status).not.toBe('diverged')
  })

  it('stops with diverged when a step would take a parameter beyond maxParam', () => {
    const r = svi(toy, undefined, { key: key(3), numSteps: 100, optimiser: sgd({ learningRate: 0.5 }), maxParam: 50 })
    expect(r.status).toBe('diverged')
    expect(r.failure).toMatch(/beyond 50|not finite|far below|could not/)
  })

  it('exposes the failure and the rollback on the state', () => {
    const alg = sviAlgorithm(toy, undefined, { optimiser: sgd({ learningRate: 2 }) })
    const run = runAlgorithm(alg, { seed: 0, maxSteps: 100 })
    expect(run.status).toBe('diverged')
    const signals = sviSignals(run.state, run.status)
    expect(signals.status).toBe('diverged')
    expect(signals.failure).toBe(run.state.failure)
    expect(Object.values(sviParams(run.state)).every((v) => toFlat(v).every(Number.isFinite))).toBe(true)
  })
})

describe('svi: the stopping rule reads the smoothed objective and waits (gap 5)', () => {
  const optimiser = adam({ learningRate: 0.05 })

  it('does not stop before minSteps and stops converged on a settled run', () => {
    const r = svi(toy, undefined, { key: key(0), numSteps: 2000, optimiser, tol: 1e-2 })
    expect(r.status).toBe('converged')
    expect(r.steps).toBeGreaterThanOrEqual(100)
    expect(r.steps).toBeLessThan(2000)
  })

  it('has a minimum number of steps and a patience', () => {
    const early = svi(toy, undefined, { key: key(0), numSteps: 2000, optimiser, tol: 1e-2 })
    const late = svi(toy, undefined, { key: key(0), numSteps: 2000, optimiser, tol: 1e-2, minSteps: 600 })
    expect(late.steps).toBeGreaterThanOrEqual(600)
    const patient = svi(toy, undefined, { key: key(0), numSteps: 2000, optimiser, tol: 1e-2, patience: 12 })
    expect(patient.steps).toBeGreaterThan(early.steps)
  })

  it('is off at the default tol of zero', () => {
    const r = svi(toy, undefined, { key: key(0), numSteps: 300, optimiser })
    expect(r.steps).toBe(300)
    expect(r.reason).toBe('budget')
  })
})

describe('svi: a run that used its budget says whether it had converged (gap 6)', () => {
  it('reports completed when the ELBO has stopped rising and stopped when it was still rising', () => {
    const settled = svi(toy, undefined, { key: key(0), numSteps: 800, optimiser: adam({ learningRate: 0.05 }) })
    expect(settled.settled).toBe(true)
    expect(settled.status).toBe('completed')
    expect(settled.reason).toBe('budget')
    const slow = svi(far, undefined, { key: key(0), numSteps: 400, optimiser: adam({ learningRate: 0.001 }) })
    expect(slow.settled).toBe(false)
    expect(slow.status).toBe('stopped')
    expect(slow.reason).toBe('budget')
    expect(slow.posterior.status).toBe('stopped')
  })

  it('says stopped for a run too short to judge', () => {
    const r = svi(toy, undefined, { key: key(0), numSteps: 20 })
    expect(r.status).toBe('stopped')
  })

  it('gives the final smoothed ELBO and the signals of a state', () => {
    const run = runAlgorithm(sviAlgorithm(toy, undefined, { optimiser: adam({ learningRate: 0.05 }) }), {
      seed: 0,
      maxSteps: 600,
    })
    const signals = sviSignals(run.state, run.status)
    expect(signals.status).toBe('completed')
    expect(signals.restarts).toBe(0)
    expect(Number.isFinite(signals.smoothedElbo)).toBe(true)
  })
})

describe('svi: clipping, warm-up, averaging, defaults that change nothing (gap 19)', () => {
  const run = (options: Record<string, unknown>, steps = 150) =>
    svi(toy, undefined, { key: key(4), numSteps: steps, optimiser: adam({ learningRate: 0.05 }), ...options })

  it('reproduces the run to the last digit with every knob at its default', () => {
    const plain = run({})
    const explicit = run({ clipNorm: 0, warmup: 0, average: 0, restarts: 0, maxParam: 1e6, blowUp: 100, window: 50 })
    expect(explicit.elbos).toEqual(plain.elbos)
    expect(toFlat(explicit.params['m_auto_loc'] as Tensor)).toEqual(toFlat(plain.params['m_auto_loc'] as Tensor))
  })

  it('clips the gradient: a small clipNorm slows a plain-gradient run', () => {
    const free = run({ optimiser: sgd({ learningRate: 0.02 }) }, 30)
    const clipped = run({ optimiser: sgd({ learningRate: 0.02 }), clipNorm: 0.01 }, 30)
    const start = run({ optimiser: sgd({ learningRate: 0 }) }, 30)
    const moved = (r: typeof free) =>
      Math.abs(
        (toFlat(r.params['m_auto_loc'] as Tensor)[0] ?? 0) - (toFlat(start.params['m_auto_loc'] as Tensor)[0] ?? 0),
      )
    expect(moved(clipped)).toBeLessThan(moved(free))
    expect(moved(clipped)).toBeGreaterThan(0)
  })

  it('warms up: the first updates are a fraction of the full ones', () => {
    const at = (options: Record<string, unknown>) => {
      const r = runAlgorithm(sviAlgorithm(toy, undefined, { optimiser: sgd({ learningRate: 0.05 }), ...options }), {
        seed: 4,
        maxSteps: 1,
      })
      return toFlat(sviParams(r.state)['m_auto_loc'] as Tensor)[0] ?? 0
    }
    const start =
      toFlat(
        runAlgorithm(sviAlgorithm(toy, undefined, { optimiser: sgd({ learningRate: 0 }) }), {
          seed: 4,
          maxSteps: 1,
        }).state.params.sites.flatMap((x) => (x.family === 'meanField' ? [x.loc] : []))[0] as Tensor,
      )[0] ?? 0
    const full = Math.abs(at({}) - start)
    const warm = Math.abs(at({ warmup: 100 }) - start)
    expect(warm).toBeCloseTo(full / 100, 12)
  })

  it('reports the running average of the parameters, which is less noisy than the last iterate', () => {
    const noisy = { optimiser: adam({ learningRate: 0.3 }), elbo: traceElbo({ numParticles: 1 }) }
    const plain = svi(toy, undefined, { key: key(5), numSteps: 400, ...noisy })
    const averaged = svi(toy, undefined, { key: key(5), numSteps: 400, ...noisy, average: 100 })
    const loc = (r: typeof plain) => toFlat(r.params['m_auto_loc'] as Tensor)[0] ?? 0
    // The posterior mean is about 0.95: the average sits nearer to it than the iterate, which carries the step noise.
    expect(loc(averaged)).not.toBe(loc(plain))
    expect(Math.abs(loc(averaged) - 0.95)).toBeLessThan(Math.abs(loc(plain) - 0.95) + 1e-9)
    const state = runAlgorithm(sviAlgorithm(toy, undefined, { ...noisy, average: 100 }), {
      seed: 5,
      maxSteps: 50,
    }).state
    expect(sviGuideParams(state)).toBe(state.averaged)
  })
})

describe('svi: restarts run several starts for a pilot and continue the best (gap 7)', () => {
  const adamFast = adam({ learningRate: 0.05 })

  it('keeps the bookkeeping: the pilots count towards the budget and the best score wins', () => {
    const run = runAlgorithm(sviAlgorithm(toy, undefined, { optimiser: adamFast, restarts: 3, restartSteps: 20 }), {
      seed: 6,
      maxSteps: 120,
    })
    const r = run.state.restart
    expect(run.steps).toBe(120)
    expect(r?.index).toBe(4)
    const scores = toFlat(r?.scores as Tensor)
    expect(scores.length).toBe(4)
    expect(r?.winner).toBe(scores.indexOf(Math.max(...scores)))
    const signals = sviSignals(run.state, run.status)
    expect(signals.restarts).toBe(3)
    expect(signals.start).toBe(r?.winner)
    // The winner's pilot is part of its run: 20 steps of the pilot and 40 after the pilots.
    expect(run.state.tick).toBe(20 + 40)
  })

  it('reports the start in progress while the pilots run', () => {
    const run = runAlgorithm(sviAlgorithm(toy, undefined, { optimiser: adamFast, restarts: 2, restartSteps: 30 }), {
      seed: 6,
      maxSteps: 40,
    })
    expect(sviSignals(run.state, run.status).start).toBe(1)
    expect(run.state.restart?.winner).toBe(-1)
  })

  it('does not end the run when one pilot diverges, and does not pick it', () => {
    const inner: ElboEstimator = traceElbo({ numParticles: 2 })
    let calls = 0
    // The first start fails at its sixth estimate; every later estimate is healthy.
    const flaky: ElboEstimator = {
      name: 'flaky',
      init: () => inner.init(),
      estimate: (k, m, g, d, p, s) => {
        calls += 1
        if (calls === 6) throw new Error('normal: scale must be positive (got 0)')
        return inner.estimate(k, m, g, d, p, s)
      },
    }
    const r = svi(toy, undefined, {
      key: key(6),
      numSteps: 150,
      elbo: flaky,
      optimiser: adamFast,
      restarts: 2,
      restartSteps: 30,
    })
    expect(r.status).not.toBe('diverged')
    expect(r.start).not.toBe(0)
    expect(r.restarts).toBe(2)
  })

  it('ends diverged when every start diverges', () => {
    const r = svi(toy, undefined, {
      key: key(6),
      numSteps: 150,
      optimiser: adamFast,
      restarts: 1,
      restartSteps: 30,
      elbo: misbehaving(8, (e) => ({ ...e, elbo: Number.NaN })),
    })
    expect(r.status).toBe('diverged')
  })

  // 5.0 s under vitest (3.7 s as plain node): 1500 steps of a single start and of the multi-start's best, 3 000 steps of an
  // autodiff ELBO of a 12-point Gaussian process. It is not made smaller because this landscape is chaotic in the budget: at 800
  // steps the multi-start ends at -25 647 and at 500 at -600 (the single start is -277 and -287), so a shorter run tests another
  // trajectory, not this claim; the cost per step is the tensor library's (a tenth of it is array allocation).
  it('finds the good optimum of a Gaussian-process posterior that a single start misses', { timeout: 30_000 }, () => {
    const program = benchmarkModel('gaussian-process-regression').program()
    const config = { key: key(3), numSteps: 1500, elbo: traceElbo({ numParticles: 4 }), optimiser: adamFast }
    const single = svi(program, undefined, config)
    const multi = svi(program, undefined, { ...config, restarts: 7, restartSteps: 100 })
    // Seed 3 from one start stops 244 nats under the log evidence; the best of eight pilots is within about 8.
    expect(finalElbo(multi)).toBeGreaterThan(finalElbo(single) + 50)
    expect(multi.start).toBeGreaterThan(0)
  })
})

describe('svi: a model with no continuous latent is refused as the method refuses it (gap 25)', () => {
  const hmm = benchmarkModel('gaussian-hmm')

  it('refuses with the sentence of the method, for the default guide and for an automatic one', () => {
    const reason = sviMethod(hmm.program()).check?.(analyse(hmm.program(), undefined)).reason ?? ''
    expect(reason).toBe('no continuous latent sites')
    expect(() => svi(hmm.program(), undefined, { key: key(0), numSteps: 5 })).toThrow(reason)
    // This one used to throw 'concat: need at least one value' from deep inside.
    expect(() =>
      svi(hmm.program(), undefined, { key: key(0), numSteps: 5, guide: autoMultivariateNormal(hmm.program()) }),
    ).toThrow(reason)
  })

  it('still runs a guide written by hand on a model with only a discrete latent', () => {
    const discrete: Model = () => {
      const c = sample('c', bernoulli({ probs: 0.4 }))
      observe('y', normal(mul(c, 2), 1), 1.5)
    }
    const guide: Model = () => {
      sample('c', bernoulli({ logits: param('q_logit', tensor(0)) }))
    }
    expect(() => svi(discrete, undefined, { key: key(0), numSteps: 5, guide })).not.toThrow()
  })
})
