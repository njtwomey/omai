// The kernel methods: each matches a closed-form posterior on a small model, puts its own tape on the run, cancels within one
// iteration, resumes from a serialised state to the same draws, publishes anytime snapshots, and says why it does not apply.
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../testing/methods.ts'
import { MODELS, Y4 } from '../../../testing/probprog.ts'
import { normal } from '../../dists/index.ts'
import { mul, relu, sub, type Tensor, toFlat } from '../../tensor/index.ts'
import { type Config, session } from '../../trace/index.ts'
import { analyse } from '../analysis.ts'
import * as d from '../model/dists/index.ts'
import { analyseSpec, defineModel } from '../model/index.ts'
import { factor, observe, sample } from '../primitives.ts'
import {
  barkerMethod,
  ellipticalSliceMethod,
  hmcMethod,
  malaMethod,
  mclmcMethod,
  rwmMethod,
  sghmcMethod,
  sgldMethod,
  sliceMethod,
} from './mcmc-methods.ts'
import { runAnytime } from './method.ts'

const exactMean = (() => {
  const precision = 1 / 4 + Y4.length / 2.25
  return Y4.reduce((a, v) => a + v, 0) / 2.25 / precision
})()
const exactSd = Math.sqrt(1 / (1 / 4 + Y4.length / 2.25))

// The `mvn` program: x ~ N((0, 1), [[1, 0.3], [0.3, 2]]), y = x0 + 2 x1 + N(0, 1) observed at 0.7.
const mvnTruth = (() => {
  const s = [
    [1, 0.3],
    [0.3, 2],
  ] as const
  const det = s[0][0] * s[1][1] - s[0][1] * s[1][0]
  const inv = [
    [s[1][1] / det, -s[0][1] / det],
    [-s[1][0] / det, s[0][0] / det],
  ] as const
  const a = [1, 2] as const
  const p = [
    [inv[0][0] + a[0] * a[0], inv[0][1] + a[0] * a[1]],
    [inv[1][0] + a[1] * a[0], inv[1][1] + a[1] * a[1]],
  ] as const
  const pdet = p[0][0] * p[1][1] - p[0][1] * p[1][0]
  const cov = [
    [p[1][1] / pdet, -p[0][1] / pdet],
    [-p[1][0] / pdet, p[0][0] / pdet],
  ] as const
  const b = [inv[0][1] * 1 + a[0] * 0.7, inv[1][1] * 1 + a[1] * 0.7] as const
  return {
    mean: [cov[0][0] * b[0] + cov[0][1] * b[1], cov[1][0] * b[0] + cov[1][1] * b[1]],
    sd: [Math.sqrt(cov[0][0]), Math.sqrt(cov[1][1])],
  }
})()

const Y10 = [0.2, -0.4, 1.1, 0.7, -1.3, 0.5, 2.0, -0.1, 0.9, 0.3]
const subTruth = { mean: Y10.reduce((a, v) => a + v, 0) / 11, sd: 1 / Math.sqrt(11) }

const normalMean = MODELS['normalMean'] as never
const run = (
  method: ReturnType<typeof rwmMethod>,
  config: Config,
  steps = 20000,
): {
  readonly mean: number
  readonly sd: number
  readonly status: string | undefined
  readonly post: ReturnType<NonNullable<typeof method.posterior>>
} => {
  const s = session(method, { config, steps, mode: 'eager', seed: 3 })
  const post = method.posterior?.(s.state, s.config) as never
  const x = Array.from((post as { draws: Record<string, { data: Float64Array }> }).draws['mu']?.data ?? [])
  const n = x.length
  const mean = x.reduce((a, v) => a + v, 0) / n
  const sd = Math.sqrt(x.reduce((a, v) => a + (v - mean) ** 2, 0) / (n - 1))
  return { mean, sd, status: s.status, post }
}

// F10: a fixed trajectory can sit near a period of a Gaussian target (mu ~ N(0, 1), y = 1 ~ N(mu, 1), posterior
// N(0.5, 0.707)). With no jitter these (leapfrog steps, seed) cells were off by 10% to 63% (L 7 seed 2: sd 0.26; the
// default L 10 on seed 2: sd 0.47); the default step size jitter of 0.5 puts every cell of L 2..16 on seeds 0..2 within 7%.
describe('hmc and the resonance of a fixed trajectory', () => {
  const gaussian = () => {
    const mu = sample('mu', normal(0, 1))
    observe('y', normal(mu, 1), 1)
  }
  const draws = (config: Config, seed: number): readonly number[] => {
    const method = hmcMethod(gaussian)
    const s = session(method, { config, steps: 20000, mode: 'eager', seed })
    const post = method.posterior?.(s.state, s.config) as never
    return Array.from((post as { draws: Record<string, { data: Float64Array }> }).draws['mu']?.data ?? [])
  }
  const error = (x: readonly number[]): number => {
    const m = x.reduce((a, v) => a + v, 0) / x.length
    const sd = Math.sqrt(x.reduce((a, v) => a + (v - m) ** 2, 0) / (x.length - 1))
    return Math.max(Math.abs(m - 0.5), Math.abs(sd - Math.SQRT1_2)) / Math.SQRT1_2
  }
  const cells: readonly (readonly [number, number])[] = [
    [7, 2],
    [8, 1],
    [10, 2],
    [15, 1],
  ]
  const base = { numChains: 1, numWarmup: 500, numDraws: 2000 }
  it('with no jitter, some step counts give a biased spread', () => {
    const worst = Math.max(...cells.map(([numSteps, seed]) => error(draws({ ...base, numSteps, jitter: 0 }, seed))))
    expect(worst).toBeGreaterThan(0.3)
  })
  it.each(cells)('with the default jitter, %i steps on seed %i match the posterior', (numSteps, seed) => {
    expect(error(draws({ ...base, numSteps }, seed))).toBeLessThan(0.1)
  })
})

describe('kernel methods on a conjugate model', () => {
  const cases: [string, (m: never) => ReturnType<typeof rwmMethod>, Config][] = [
    ['rwm', rwmMethod, { numChains: 2, numWarmup: 300, numDraws: 1500 }],
    ['mala', malaMethod, { numChains: 2, numWarmup: 200, numDraws: 800 }],
    ['barker', barkerMethod, { numChains: 2, numWarmup: 200, numDraws: 1500 }],
    ['hmc', hmcMethod, { numChains: 2, numWarmup: 200, numDraws: 600, numSteps: 5 }],
    ['slice', sliceMethod, { numChains: 2, numWarmup: 100, numDraws: 800 }],
    ['elliptical-slice', ellipticalSliceMethod, { numChains: 2, numWarmup: 50, numDraws: 800 }],
  ]
  for (const [name, make, config] of cases)
    it(`${name} matches the closed-form posterior`, () => {
      const r = run(make(normalMean), config)
      expect(r.status).toBe('converged')
      expect(Math.abs(r.mean - exactMean)).toBeLessThan(0.15)
      expect(Math.abs(r.sd - exactSd)).toBeLessThan(0.1)
    })
})

describe('hmcMethod with a compiled gradient', () => {
  it('draws the same bits from far fewer runs of the program', () => {
    let runs = 0
    const counted = (): void => {
      runs++
      ;(MODELS['mvn'] as () => void)()
    }
    const draw = (compile: boolean) => {
      runs = 0
      const config = { numChains: 2, numWarmup: 40, numDraws: 30, numSteps: 5, compile }
      const s = session(hmcMethod(counted), { config, steps: 200, mode: 'eager', seed: 3 })
      return { status: s.status, chains: s.state.chains.map((ch) => ch.kept), runs }
    }
    const off = draw(false)
    const on = draw(true)
    expect(on.status).toBe('converged')
    expect(on.chains).toEqual(off.chains)
    expect(on.chains[0]).toHaveLength(30)
    expect(on.runs).toBeLessThan(off.runs / 20)
  })
})

describe('mclmcMethod', () => {
  it('matches the linear-Gaussian posterior of a two-dimensional model, to within its step-size bias', () => {
    const m = mclmcMethod(MODELS['mvn'] as never)
    const s = session(m, {
      config: { numChains: 2, numWarmup: 400, numDraws: 1500 },
      steps: 20000,
      mode: 'eager',
      seed: 2,
    })
    expect(s.status).toBe('converged')
    const post = m.posterior?.(s.state, s.config)
    const x = Array.from(post?.draws?.['x']?.data ?? [])
    const n = x.length / 2
    for (const j of [0, 1]) {
      const v = Float64Array.from({ length: n }, (_, i) => x[2 * i + j] ?? 0)
      const mean = v.reduce((a, b) => a + b, 0) / n
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1))
      expect(Math.abs(mean - (mvnTruth.mean[j] as number))).toBeLessThan(0.15)
      expect(Math.abs(sd - (mvnTruth.sd[j] as number))).toBeLessThan(0.15)
    }
  })

  it('needs two unconstrained coordinates, and says so', () => {
    expect(() => session(mclmcMethod(normalMean), { config: { numWarmup: 20 }, steps: 10 })).toThrow(
      /two unconstrained/,
    )
  })
})

describe('elliptical slice on a model with several Gaussian latents', () => {
  it('matches the multivariate normal posterior and the logistic model applies', () => {
    const m = ellipticalSliceMethod(MODELS['mvn'] as never)
    const s = session(m, {
      config: { numChains: 2, numWarmup: 50, numDraws: 1500 },
      steps: 20000,
      mode: 'eager',
      seed: 4,
    })
    const x = Array.from(m.posterior?.(s.state, s.config).draws?.['x']?.data ?? [])
    const n = x.length / 2
    const mean0 = Array.from({ length: n }, (_, i) => x[2 * i] ?? 0).reduce((a, b) => a + b, 0) / n
    expect(Math.abs(mean0 - (mvnTruth.mean[0] as number))).toBeLessThan(0.15)
    expect(
      ellipticalSliceMethod(MODELS['logistic'] as never).check?.(analyse(MODELS['logistic'] as never, undefined))
        .applies,
    ).toBe(true)
  })

  it('says why it does not apply to a hierarchical or non-Gaussian model', () => {
    const m = ellipticalSliceMethod(MODELS['schools'] as never)
    const v = m.check?.(analyse(MODELS['schools'] as never, undefined))
    expect(v).toMatchObject({ applies: false, missing: ['Gaussian priors'] })
    expect(
      ellipticalSliceMethod(MODELS['gammaPoisson'] as never).check?.(
        analyse(MODELS['gammaPoisson'] as never, undefined),
      ).applies,
    ).toBe(false)
    const spec = defineModel('hier', (b) => {
      const mu = b.latent('mu', d.normal(0, 1))
      b.observe('y', d.normal(b.latent('theta', d.normal(mu, 1)), 1), b.data('y', { dims: ['n'] }))
    })
    expect(m.check?.(analyseSpec(spec)).applies).toBe(false)
    expect(() => session(m, { steps: 5 })).toThrow(/elliptical-slice/)
  })
})

describe('the stochastic-gradient methods', () => {
  const sub = MODELS['subsampled'] as never
  for (const [name, make, config] of [
    ['sgld', sgldMethod, { numChains: 2, numWarmup: 300, numDraws: 2500, stepSize: 0.005 }],
    ['sghmc', sghmcMethod, { numChains: 2, numWarmup: 300, numDraws: 1500, stepSize: 0.01, numSteps: 5, friction: 1 }],
  ] as const)
    it(`${name} samples the posterior of a subsampled plate, with minibatch gradients`, () => {
      const m = make(sub)
      const s = session(m, { config, steps: 20000, mode: 'eager', seed: 5 })
      const x = Array.from(m.posterior?.(s.state, s.config).draws?.['mu']?.data ?? [])
      const mean = x.reduce((a, v) => a + v, 0) / x.length
      const sd = Math.sqrt(x.reduce((a, v) => a + (v - mean) ** 2, 0) / (x.length - 1))
      expect(Math.abs(mean - subTruth.mean)).toBeLessThan(0.2)
      // Minibatch noise widens the draws a little: the spread is the posterior's within a factor.
      expect(sd).toBeGreaterThan(subTruth.sd * 0.6)
      expect(sd).toBeLessThan(subTruth.sd * 2)
    })

  it('uses the exact gradient on a program with no subsampled plate', () => {
    const m = sgldMethod(normalMean)
    const s = session(m, {
      config: { numChains: 2, numWarmup: 200, numDraws: 3000, stepSize: 0.02 },
      steps: 20000,
      mode: 'eager',
    })
    const x = Array.from(m.posterior?.(s.state, s.config).draws?.['mu']?.data ?? [])
    expect(Math.abs(x.reduce((a, v) => a + v, 0) / x.length - exactMean)).toBeLessThan(0.2)
  })
})

describe('the method convention', () => {
  const small = { numChains: 2, numWarmup: 40, numDraws: 30 }
  const methods = [
    ['rwm', rwmMethod, small, normalMean],
    ['mala', malaMethod, small, normalMean],
    ['barker', barkerMethod, small, normalMean],
    ['hmc', hmcMethod, small, normalMean],
    ['slice', sliceMethod, small, normalMean],
    ['elliptical-slice', ellipticalSliceMethod, small, normalMean],
    ['mclmc', mclmcMethod, { ...small, numWarmup: 60 }, MODELS['mvn'] as never],
    ['sgld', sgldMethod, { ...small, stepSize: 0.01 }, MODELS['subsampled'] as never],
  ] as const
  for (const [name, make, config, model] of methods) {
    it(`${name}: its tape, a cancel within one step, a resume that equals the run, and anytime snapshots`, () => {
      const m = make(model)
      const s = session(m, { config, steps: 500, mode: 'eager', logs: 'all' })
      const run0 = s.run()
      const paths = new Set(run0.events.flatMap((e) => (e.type === 'message' ? [e.kind] : 'name' in e ? [e.name] : [])))
      for (const p of ['mcmc/accept', 'mcmc/kept', 'mcmc/stage', 'mcmc/logDensity', 'init/tries'])
        expect(paths.has(p), p).toBe(true)
      // A step is one iteration of every chain: init, the warm-up, the draws.
      expect(s.t).toBe(1 + config.numWarmup + config.numDraws)
      expect(s.probe(s.t, 'mcmc/snapshot')).toMatchObject({ engine: name, status: 'completed' })
      expectCancelAndContinue(m, { config, steps: 500, cancelAfterSlices: 7 })
      expectResumeEqual(m, { config, steps: 500, at: 20 })
      expectResumeEqual(m, { config, steps: 500, at: 1 + config.numWarmup + 8 })
      const snaps = expectSnapshotCadence(m, {
        config: { ...config, numDraws: 400 },
        steps: 5000,
        budgetMs: 2500,
        everyMs: 1000,
        tick: 100,
      })
      expect(snaps.length).toBeGreaterThanOrEqual(2)
    })
  }

  it('stops at a step budget and says whether it applies', () => {
    const m = rwmMethod(normalMean)
    const s = session(m, { config: { ...small, budgetSteps: 12, snapshotEverySteps: 5 }, steps: 500 })
    const seen: number[] = []
    const r = runAnytime(s, { onSnapshot: (x) => seen.push(x.t) })
    expect([r.reason, r.t, seen]).toEqual(['budget', 12, [5, 10, 12]])
    const noLatent = defineModel('none', (b) => void b.observe('y', d.normal(0, 1), b.data('y', { dims: ['n'] })))
    expect(m.check?.(analyseSpec(noLatent))).toMatchObject({ applies: false, missing: ['continuous latents'] })
  })
})

describe('a chain that leaves the finite numbers', () => {
  // A wall of slope -1.7e308 past x = 1: an unadjusted step from there overflows, so a chain that starts past it is lost,
  // while one that starts below it stays near 0 and never gets there.
  const wall = (): void => {
    const x = sample('x', normal(0, 1))
    factor('wall', mul(relu(sub(x, 1)), -1.7e308))
  }
  const run = (numChains: number) => {
    const m = sgldMethod(wall)
    const config = { numChains, numWarmup: 0, numDraws: 30, stepSize: 1.2, temperature: 0.01 }
    const s = session(m, { config, steps: 500, mode: 'eager', seed: 7 })
    const x = toFlat(m.posterior?.(s.state, s.config).draws?.['x'] as Tensor)
    const chains = Array.from({ length: numChains }, (_, k) => x.slice(k * 30, (k + 1) * 30))
    return { s, chains }
  }

  it('leaves the other chains their draws, and the run ends diverged', () => {
    const { s, chains } = run(4)
    expect([s.status, s.t]).toEqual(['diverged', 31])
    expect(chains.map((c) => c.filter(Number.isFinite).length)).toEqual([0, 0, 30, 30])
    // The means of the two chains that stayed, as the step keys draw them (seed 7: the first two chains start past the wall).
    expect(chains[2]?.reduce((a, b) => a + b, 0)).toBeCloseTo(30 * 0.00554073, 6)
    expect(chains[3]?.reduce((a, b) => a + b, 0)).toBeCloseTo(30 * 0.0495582, 5)
  })

  it('ends at once when no chain is left', () => {
    const { s } = run(1)
    expect([s.status, s.t]).toEqual(['diverged', 2])
  })
})

describe('mass matrix variants', () => {
  it('hmc learns a dense and a low-rank mass matrix of the correlated posterior, and the draws match the closed form', {
    timeout: 30_000,
  }, () => {
    for (const config of [{ dense: true }, { dense: true, lowRank: 1 }, { dense: false }]) {
      const m = hmcMethod(MODELS['mvn'] as never)
      const s = session(m, {
        config: { numChains: 2, numWarmup: 300, numDraws: 500, numSteps: 6, ...config },
        steps: 20000,
        mode: 'eager',
        seed: 7,
      })
      const x = Array.from(m.posterior?.(s.state, s.config).draws?.['x']?.data ?? [])
      const n = x.length / 2
      const mean0 = Array.from({ length: n }, (_, i) => x[2 * i] ?? 0).reduce((a, b) => a + b, 0) / n
      expect(Math.abs(mean0 - (mvnTruth.mean[0] as number)), JSON.stringify(config)).toBeLessThan(0.15)
      const parameters = m.posterior?.(s.state, s.config).diagnostics['parameters'] as { inverseMassMatrix: number[] }[]
      expect(parameters[0]?.inverseMassMatrix.length).toBe(config.dense ? 4 : 2)
    }
  })
})
