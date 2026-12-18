import { describe, expect, it } from 'vitest'
import { foldIn, key } from '../random/index.ts'
import { full, item, mul, tensor, toArray, type Value, where } from '../tensor/index.ts'
import { encodeState, nullTracer, runAlgorithm, startRun, stepContext } from '../trace/index.ts'
import * as D from './index.ts'

const schedule = D.linearSchedule()
const [m, s] = [2, 0.5]
const gaussian = D.gaussianMixtureTruth({ means: [[m]], stds: s })

/** The probability-flow ODE's flow map of N(m, s^2) data, which keeps the standardised coordinate: x_T to x_0. */
const flowMap = (xT: number, tMax: number): number => {
  const a = schedule.alpha(tMax)
  return m + (s * (xT - a * m)) / Math.sqrt(a * a * s * s + schedule.sigma(tMax) ** 2)
}

/** Run a sampler from the start of `seed`, returning the samples and the flow-map prediction for the same starts. */
function runFrom(
  method: D.SamplerMethod,
  steps: number,
  seed: number,
  prediction: D.DiffusionPrediction = 'epsilon',
  spacing: D.TimeSpacing = 'uniform',
) {
  const options: D.DiffusionSamplerOptions = {
    schedule,
    model: gaussian.model(schedule, prediction),
    prediction,
    shape: [200, 1],
    steps,
    method,
    spacing,
  }
  const algorithm = D.diffusionSampler(options)
  const start = algorithm.init(foldIn(key(seed), 0)).x
  const end = runAlgorithm(algorithm, { maxSteps: steps + 1, seed }).state.x
  const want = (toArray(start) as number[][]).map((r) => flowMap(r[0] ?? 0, schedule.tMax))
  const got = (toArray(end) as number[][]).map((r) => r[0] ?? 0)
  const error = Math.sqrt(got.reduce((a, g, i) => a + (g - (want[i] ?? 0)) ** 2, 0) / got.length)
  return { error, got }
}

describe('deterministic reverse samplers against the exact flow map', () => {
  it('converge to the probability-flow map of a Gaussian as the steps grow, DDIM and Euler at first order', () => {
    for (const method of ['ddim', 'euler'] as const) {
      const [e10, e20, e40, e80] = [10, 20, 40, 80].map((n) => runFrom(method, n, 1).error)
      expect(e80, method).toBeLessThan((e40 ?? 0) * 0.7)
      expect(e40, method).toBeLessThan((e20 ?? 0) * 0.7)
      expect(e20, method).toBeLessThan((e10 ?? 0) * 0.7)
      expect(e80, method).toBeLessThan(0.05)
    }
  })

  it('are second order for Heun and DPM-Solver-2: much smaller error at the same number of steps', () => {
    const first = runFrom('ddim', 20, 2).error
    for (const method of ['heun', 'dpm2'] as const) {
      const [e10, e20, e40] = [10, 20, 40].map((n) => runFrom(method, n, 2).error)
      expect(e20, method).toBeLessThan(first / 2)
      // Halving the step cuts a second-order error by about four.
      expect((e20 ?? 0) / (e40 ?? 1), `${method} ratio`).toBeGreaterThan(2.8)
      expect((e10 ?? 0) / (e20 ?? 1), `${method} ratio`).toBeGreaterThan(2.8)
    }
  })

  it('give the same samples whichever parameterisation the exact model is written in', () => {
    const reference = runFrom('ddim', 30, 3, 'epsilon').got
    for (const prediction of ['x0', 'v', 'score'] as const) {
      const g = runFrom('ddim', 30, 3, prediction).got
      for (const [i, v] of g.entries()) expect(v, prediction).toBeCloseTo(reference[i] ?? Number.NaN, 8)
    }
  })

  it('reach the data distribution: the mean and spread of the samples', () => {
    for (const [method, spacing] of [
      ['ddim', 'logSnr'],
      ['heun', 'karras'],
      ['dpm2', 'logSnr'],
    ] as const) {
      const { got } = runFrom(method, 60, 4, 'epsilon', spacing)
      const mu = got.reduce((a, v) => a + v, 0) / got.length
      const sd = Math.sqrt(got.reduce((a, v) => a + (v - mu) ** 2, 0) / got.length)
      expect(mu, method).toBeCloseTo(m, 0)
      expect(sd, method).toBeCloseTo(s, 1)
    }
  })
})

describe('the stochastic samplers', () => {
  const posterior = (t: number, sNext: number): { mean: (x: number, x0: number) => number; variance: number } => {
    const [at, st, as, ss] = [schedule.alpha(t), schedule.sigma(t), schedule.alpha(sNext), schedule.sigma(sNext)]
    const transition = at / as
    const t2s = st * st - transition * transition * ss * ss
    return {
      mean: (x, x0) => ((transition * ss * ss) / (st * st)) * x + ((as * t2s) / (st * st)) * x0,
      variance: (t2s * ss * ss) / (st * st),
    }
  }

  it('takes DDPM steps with the posterior mean and variance of the forward process', () => {
    // One step from t = 0.6 to 0.5 on a known point: the mean is the DDPM posterior mean and the spread its variance.
    const [t, sNext] = [0.6, 0.5]
    const x = tensor(Array.from({ length: 4000 }, () => [1.3]))
    const model = gaussian.model(schedule, 'epsilon')
    const algorithm = D.ddpmSampler({ schedule, model, shape: [4000, 1], steps: 2, times: [t, sNext, 0] })
    const state = { x, x0Hat: x, step: 0, t } as D.SamplerState
    const next = algorithm.step(state, stepContext(0, key(3), startRun(nullTracer, { name: 'x', seed: 0, config: {} })))
    const x0Hat = item(
      D.toX0AndNoise('epsilon', model(tensor([[1.3]]), t), [[1.3]], schedule.alpha(t), schedule.sigma(t)).x0,
    )
    const want = posterior(t, sNext)
    const values = (toArray(next.x) as number[][]).map((r) => r[0] ?? 0)
    const mu = values.reduce((a, v) => a + v, 0) / values.length
    const variance = values.reduce((a, v) => a + (v - mu) ** 2, 0) / values.length
    expect(Math.abs(mu - want.mean(1.3, x0Hat))).toBeLessThan(4 * Math.sqrt(want.variance / values.length))
    expect(variance).toBeGreaterThan(want.variance * 0.9)
    expect(variance).toBeLessThan(want.variance * 1.1)
  })

  it('is DDPM when DDIM takes eta = 1 (same noise), and deterministic when eta = 0', () => {
    const base = { schedule, model: gaussian.model(schedule, 'epsilon'), shape: [20, 1], steps: 15 } as const
    const ddpm = D.sampleDiffusion({ ...base, method: 'ddpm' }, key(8)).x
    const eta1 = D.sampleDiffusion({ ...base, method: 'ddim', eta: 1 }, key(8)).x
    expect(toArray(eta1)).toEqual(toArray(ddpm))
    const a = D.sampleDiffusion({ ...base, method: 'ddim' }, key(8)).x
    const b = D.sampleDiffusion({ ...base, method: 'ddim' }, key(8)).x
    expect(toArray(a)).toEqual(toArray(b))
  })

  it('reach the data distribution too as the steps grow: ancestral sampling is biased at few steps and converges', () => {
    const spread = (steps: number, eta: number): { mu: number; sd: number } => {
      const { x } = D.sampleDiffusion(
        { schedule, model: gaussian.model(schedule, 'epsilon'), shape: [2000, 1], steps, eta },
        key(6),
      )
      const values = (toArray(x) as number[][]).map((r) => r[0] ?? 0)
      const mu = values.reduce((a, v) => a + v, 0) / values.length
      return { mu, sd: Math.sqrt(values.reduce((a, v) => a + (v - mu) ** 2, 0) / values.length) }
    }
    for (const eta of [0.5, 1]) {
      const [coarse, fine] = [spread(25, eta), spread(400, eta)]
      expect(fine.mu, `eta ${eta}`).toBeCloseTo(m, 1)
      expect(Math.abs(fine.sd - s), `eta ${eta} fine`).toBeLessThan(0.03)
      expect(Math.abs(fine.sd - s), `eta ${eta} closer`).toBeLessThan(Math.abs(coarse.sd - s) + 0.01)
    }
  })

  it('samples a two-dimensional mixture: every point near a mode, all modes visited', () => {
    const truth = D.gaussianMixtureTruth({
      means: [
        [-2, -2],
        [2, -2],
        [-2, 2],
        [2, 2],
      ],
      stds: 0.3,
    })
    const { x } = D.sampleDiffusion(
      { schedule, model: truth.model(schedule, 'epsilon'), shape: [800, 2], steps: 60, method: 'heun' },
      key(2),
    )
    const rows = toArray(x) as number[][]
    const modes = [
      [-2, -2],
      [2, -2],
      [-2, 2],
      [2, 2],
    ]
    const counts = [0, 0, 0, 0]
    let near = 0
    for (const r of rows) {
      const d = modes.map((c) => Math.hypot((r[0] ?? 0) - (c[0] ?? 0), (r[1] ?? 0) - (c[1] ?? 0)))
      const k = d.indexOf(Math.min(...d))
      counts[k] = (counts[k] ?? 0) + 1
      if ((d[k] ?? 9) < 1.2) near += 1
    }
    expect(near / rows.length).toBeGreaterThan(0.97)
    for (const c of counts) expect(c / rows.length).toBeGreaterThan(0.18)
  })

  it('concentrates on a component under classifier-free guidance, more as the scale grows', () => {
    const truth = D.gaussianMixtureTruth({
      means: [
        [-2, 0],
        [2, 0],
        [0, 3],
      ],
      stds: 0.3,
    })
    const share = (scale: number): number => {
      const model = D.guidedModel(
        truth.conditionalModel(1, schedule, 'epsilon'),
        truth.model(schedule, 'epsilon'),
        scale,
      )
      const { x } = D.sampleDiffusion({ schedule, model, shape: [300, 2], steps: 40, method: 'ddim' }, key(10))
      const rows = toArray(x) as number[][]
      return rows.filter((r) => (r[0] ?? 0) > 1).length / rows.length
    }
    const [unguided, mild, strong] = [share(0), share(1), share(3)]
    expect(unguided).toBeLessThan(0.5)
    expect(mild).toBeGreaterThan(0.95)
    expect(strong).toBeGreaterThan(0.95)
  })
})

describe('the sampler as an algorithm', () => {
  it('serialises its state and resumes to the same samples', () => {
    const options = {
      schedule,
      model: gaussian.model(schedule, 'epsilon'),
      shape: [5, 1],
      steps: 12,
      method: 'ddpm',
    } as const
    const algorithm = D.diffusionSampler(options)
    const full = runAlgorithm(algorithm, { maxSteps: 13, seed: 4 }).state
    const half = runAlgorithm(algorithm, { maxSteps: 5, seed: 4 })
    const stored = encodeState(algorithm, half.state)
    expect(stored).toBeDefined()
    const resumed = runAlgorithm(algorithm, {
      maxSteps: 13,
      seed: 4,
      start: { state: stored, step: 5, serialised: true },
    }).state
    expect(toArray(resumed.x)).toEqual(toArray(full.x))
    expect(full.step).toBe(12)
    expect(full.t).toBe(0)
  })

  it('has the contract paths and logs the cloud, the clean estimate and the noise level', () => {
    expect(Object.keys(D.diffusionSamplerContract).sort()).toEqual([
      'sampler/cloud',
      'sampler/evaluations',
      'sampler/noiseLevel',
      'sampler/step',
      'sampler/time',
      'sampler/x0Hat',
      'sampler/xt',
    ])
    const algorithm = D.diffusionSampler({
      schedule,
      model: gaussian.model(schedule, 'epsilon'),
      shape: [3, 1],
      steps: 4,
    })
    const logged: string[] = []
    const ctx = {
      ...stepContext(0, key(1), startRun(nullTracer, { name: 'x', seed: 0, config: {} })),
      log: (path: string) => void logged.push(path),
    }
    algorithm.step(algorithm.init(key(0)), ctx)
    expect(logged).toEqual([
      'sampler/xt',
      'sampler/x0Hat',
      'sampler/noiseLevel',
      'sampler/time',
      'sampler/step',
      'sampler/evaluations',
    ])
    const cloud = D.diffusionSamplerContract['sampler/cloud']
    expect(cloud.kind).toBe('derived')
  })

  it('carries the other samples to zero noise when one leaves the finite numbers', () => {
    const clean = gaussian.model(schedule, 'epsilon')
    const options = { schedule, shape: [4, 1], steps: 10 }
    // From half way on the model has no number for the first sample.
    const patchy = (x: Value, t: number): Value =>
      t < 0.5 ? where(tensor([[true], [false], [false], [false]]), Number.NaN, clean(x, t)) : clean(x, t)
    const lost = runAlgorithm(D.ddimSampler({ ...options, model: patchy }), { maxSteps: 20 })
    const whole = runAlgorithm(D.ddimSampler({ ...options, model: clean }), { maxSteps: 20 })
    expect([lost.status, lost.steps, lost.state.t]).toEqual(['diverged', 10, 0])
    expect((toArray(lost.state.x) as number[][]).slice(1)).toEqual((toArray(whole.state.x) as number[][]).slice(1))
  })

  it('ends at once when no sample is left', () => {
    const clean = gaussian.model(schedule, 'epsilon')
    const model = (x: Value, t: number): Value => (t < 0.5 ? mul(clean(x, t), Number.NaN) : clean(x, t))
    const r = runAlgorithm(D.ddimSampler({ schedule, model, shape: [4, 1], steps: 10 }), { maxSteps: 20 })
    expect(r.status).toBe('diverged')
    expect(r.steps).toBeLessThan(10)
  })

  it('refuses times that do not end at zero', () => {
    expect(() =>
      D.diffusionSampler({
        schedule,
        model: gaussian.model(schedule, 'epsilon'),
        shape: [1, 1],
        steps: 3,
        times: [1, 0.5, 0.2],
      }),
    ).toThrow()
  })

  it('lists the samplers with their properties', () => {
    expect(D.samplerProperties.heun.order).toBe(2)
    expect(D.samplerProperties.ddpm.stochastic).toBe(true)
  })

  it('clips an infinite clean-sample estimate to the bound instead of producing NaN', () => {
    const algorithm = D.diffusionSampler({
      schedule,
      model: () => full([4, 1], Number.POSITIVE_INFINITY),
      prediction: 'x0',
      shape: [4, 1],
      steps: 2,
      clipX0: [-1, 1],
    })
    const { state } = runAlgorithm(algorithm, { maxSteps: 3, seed: 0 })
    expect((toArray(state.x) as number[][]).every(([v]) => Number.isFinite(v))).toBe(true)
  })
})

describe('the fourth-order sampler, a given start and the count of model evaluations', () => {
  /** The exact score of N(m, s^2) data, and the probability-flow drift it gives, as plain numbers. */
  const score = (x: number, t: number): number =>
    -(x - schedule.alpha(t) * m) / (schedule.alpha(t) ** 2 * s * s + schedule.sigma(t) ** 2)
  const flow = (x: number, t: number): number =>
    schedule.drift(t) * x - 0.5 * schedule.diffusionSquared(t) * score(x, t)

  it('takes the classical Runge-Kutta step on the probability flow and then an Euler step to zero noise', () => {
    const times = [1, 0.4, 0]
    const start = [1.5, -0.3, 0.8]
    const algorithm = D.diffusionSampler({
      schedule,
      model: gaussian.model(schedule, 'epsilon'),
      shape: [3, 1],
      steps: 2,
      method: 'rk4',
      times,
      start: tensor(start.map((v) => [v])),
    })
    const end = (toArray(runAlgorithm(algorithm, { maxSteps: 3, seed: 1 }).state.x) as number[][]).map((r) => r[0] ?? 0)
    start.forEach((x0, i) => {
      const h = 0.4 - 1
      const k1 = flow(x0, 1)
      const k2 = flow(x0 + 0.5 * h * k1, 0.7)
      const k3 = flow(x0 + 0.5 * h * k2, 0.7)
      const k4 = flow(x0 + h * k3, 0.4)
      const mid = x0 + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
      expect(end[i]).toBeCloseTo(mid + (0 - 0.4) * flow(mid, 0.4), 10)
    })
  })

  it('is fourth order in the steps: 10 steps beat 20 of Heun at about the same evaluations, and halving the step cuts the error', () => {
    const [e5, e10] = [5, 10].map((n) => runFrom('rk4', n, 2).error)
    expect(e10).toBeLessThan((e5 ?? 0) / 10)
    expect(e10).toBeLessThan(runFrom('heun', 20, 2).error / 5)
    expect(D.samplerProperties.rk4).toEqual({ stochastic: false, order: 4, evaluationsPerStep: 4 })
  })

  it('starts from the cloud it is given in place of a draw, and refuses a cloud of another shape', () => {
    const start = tensor([[1], [2], [3]])
    const options = { schedule, model: gaussian.model(schedule, 'epsilon'), shape: [3, 1], steps: 4, start }
    const algorithm = D.diffusionSampler(options)
    expect(toArray(algorithm.init(key(0)).x)).toEqual([[1], [2], [3]])
    expect(toArray(algorithm.init(key(9)).x)).toEqual([[1], [2], [3]])
    // Two deterministic samplers from one start end together as the steps grow.
    const ends = (['ddim', 'rk4'] as const).map((method) =>
      (
        toArray(
          runAlgorithm(D.diffusionSampler({ ...options, method, steps: 40 }), { maxSteps: 41, seed: 1 }).state.x,
        ) as number[][]
      ).map((r) => r[0] ?? 0),
    )
    ends[0]?.forEach((v, i) => {
      expect(Math.abs(v - (ends[1]?.[i] ?? Number.NaN))).toBeLessThan(0.2)
    })
    expect(() => D.diffusionSampler({ ...options, shape: [2, 1] })).toThrow(expect.objectContaining({ code: 'shape' }))
  })

  it('counts the evaluations the model is asked for, after every step, for every method and with RePaint repeats', () => {
    for (const method of ['ddpm', 'ddim', 'euler', 'heun', 'dpm2', 'rk4'] as const) {
      for (const resample of [1, 3]) {
        let calls = 0
        const exact = gaussian.model(schedule, 'epsilon')
        const algorithm = D.diffusionSampler({
          schedule,
          model: (x, t) => {
            calls++
            return exact(x, t)
          },
          shape: [4, 1],
          steps: 6,
          method,
          known: { mask: [0], values: [0], resample },
        })
        const logged: number[] = []
        const seen: number[] = []
        const run = startRun(nullTracer, { name: 'x', seed: 0, config: {} })
        let state = algorithm.init(key(0))
        for (let i = 0; i < 6; i++) {
          const ctx = {
            ...stepContext(i, key(i + 1), run),
            log: (path: string, value: unknown) => {
              if (path === 'sampler/evaluations') logged.push(value as number)
            },
          }
          state = algorithm.step(state, ctx)
          seen.push(calls)
        }
        expect(logged, `${method} ${resample}`).toEqual(seen)
        const per = D.samplerProperties[method].evaluationsPerStep * resample
        expect(calls, `${method} ${resample}`).toBe(5 * per + 1)
      }
    }
  })
})
