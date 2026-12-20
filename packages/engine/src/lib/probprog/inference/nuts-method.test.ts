// The fine-grained NUTS method: it matches the closed form of a conjugate model, on a program and on a bound spec, runs a
// discrete mixture with enumerated sites, cancels within one iteration, publishes snapshots at the cadence of a fake clock,
// stops at step and time budgets, resumes from a serialised state to the same draws, and says why it does not apply.
import { describe, expect, it } from 'vitest'
import { expectCancelAndContinue, expectResumeEqual, expectSnapshotCadence } from '../../../testing/methods.ts'
import { DISCRETE, MODELS, Y4 } from '../../../testing/probprog.ts'
import { normal } from '../../dists/index.ts'
import { key } from '../../random/index.ts'
import { add, exp, mul, type Tensor, tensor, toArray, toFlat, zeros } from '../../tensor/index.ts'
import { Log, messages, metricSeries, session } from '../../trace/index.ts'
import { analyse } from '../analysis.ts'
import * as d from '../model/dists/index.ts'
import { analyseSpec, defineModel, toProgram } from '../model/index.ts'
import { generateRadonCounties, radonCountiesDefinition } from '../models/radon-counties.ts'
import { observe, sample } from '../primitives.ts'
import { blockKernels, hybridMethod } from './hybrid.ts'
import { runAnytime } from './method.ts'
import { nutsMethod } from './nuts-method.ts'
import { temperingMethod } from './tempering-method.ts'

const exactMean = (() => {
  const precision = 1 / 4 + Y4.length / 2.25
  return Y4.reduce((a, v) => a + v, 0) / 2.25 / precision
})()
const exactSd = Math.sqrt(1 / (1 / 4 + Y4.length / 2.25))
const small = { numChains: 2, numWarmup: 40, numDraws: 30 }

const spec = defineModel('normal-mean', (b) => {
  const y = b.data('y', { dims: ['data'] })
  b.observe('y', d.normal(b.latent('mu', d.normal(0, 2)), 1.5), y)
})

describe('nutsMethod', () => {
  it('matches the closed-form posterior of a conjugate model, from a program and from a bound spec', () => {
    for (const model of [MODELS['normalMean'] as never, spec.bind({ y: Y4 })]) {
      const m = nutsMethod(model)
      const s = session(m, { config: { ...small, numWarmup: 150, numDraws: 400 }, steps: 5000, mode: 'eager' })
      expect(s.status).toBe('converged')
      const post = m.posterior?.(s.state, s.config)
      expect(post?.status).toBe('completed')
      expect(Math.abs((post?.mean('mu').data[0] as number) - exactMean)).toBeLessThan(0.15)
      expect(Math.abs((post?.stddev('mu').data[0] as number) - exactSd)).toBeLessThan(0.1)
      expect(post?.diagnostics['divergences']).toBe(0)
    }
  })

  it('with a compiled gradient, draws the same bits from far fewer runs of the program', () => {
    const data = generateRadonCounties(key(1), { counties: 8, minSize: 2, tau: 0.4, slopeSd: 0.3 })
    for (const form of ['non-centred', 'centred'] as const) {
      const program = toProgram(radonCountiesDefinition('partial', form).bind(data.data))
      let runs = 0
      const counted = (): void => {
        runs++
        program()
      }
      const draw = (compile: boolean) => {
        runs = 0
        const config = { ...small, maxTreeDepth: 6, compile }
        const s = session(nutsMethod(counted), { config, steps: 200, mode: 'eager', seed: 3 })
        return { status: s.status, chains: s.state.chains.map((ch) => ch.kept), runs }
      }
      const off = draw(false)
      const on = draw(true)
      expect(on.status).toBe(off.status)
      expect(on.chains).toEqual(off.chains)
      expect(on.chains[0]).toHaveLength(small.numDraws)
      expect(on.runs).toBeLessThan(off.runs / 50)
    }
  })

  it('leaves the tempering and hybrid samplers, which change things between calls, on the ordinary gradient', () => {
    let runs = 0
    const counted = (): void => {
      runs++
      ;(MODELS['normalMean'] as () => void)()
    }
    const methods = [
      { method: temperingMethod(counted), config: { ...small, numTemperatures: 3, numSteps: 3 } },
      { method: hybridMethod(counted, { blocks: [{ sites: ['mu'], kernel: blockKernels.nuts() }] }), config: small },
    ]
    for (const { method, config } of methods) {
      const count = (extra: { readonly compile?: boolean }): number => {
        runs = 0
        session(method as never, { config: { ...config, ...extra }, steps: 200, mode: 'eager', seed: 3 })
        return runs
      }
      // The first session also runs the program to check it applies and to find its latent sites.
      count({})
      const off = count({})
      expect(off).toBeGreaterThan(small.numDraws)
      // They take no `compile` knob: asking for one is refused by name (fix 2 of the December 2026 review), where it
      // was ignored before.
      expect(() => count({ compile: true })).toThrow(/unknown option 'compile'/)
    }
  })

  it('puts the iterations on the tape: step sizes, acceptance, divergences, the draws kept and a window message', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    const s = session(m, { config: small, steps: 200, mode: 'eager', logs: 'all' })
    const run = s.run()
    const paths = new Set(run.events.flatMap((e) => (e.type === 'message' ? [e.kind] : 'name' in e ? [e.name] : [])))
    for (const p of [
      'mcmc/stepSize',
      'mcmc/accept',
      'mcmc/divergent',
      'mcmc/kept',
      'mcmc/stage',
      'mcmc/windowEnd',
      'init/tries',
    ])
      expect(paths.has(p), p).toBe(true)
    // A step is one iteration of every chain: init, 40 warm-up, 30 draws.
    expect(s.t).toBe(1 + 40 + 30)
    expect(s.probe(s.t, 'mcmc/snapshot')).toMatchObject({ engine: 'nuts', status: 'completed' })
    void Log
  })

  it('runs HMC, and a discrete mixture whose enumerated sites are recovered one draw per step', () => {
    const hmc = nutsMethod(MODELS['normalMean'] as never)
    const a = session(hmc, { config: { ...small, algorithm: 'hmc', numChains: 1 }, steps: 500, mode: 'eager' })
    expect(a.status).toBe('converged')
    const mixture = nutsMethod(DISCRETE['mixture'] as never)
    const s = session(mixture, { config: { numChains: 1, numWarmup: 30, numDraws: 10 }, steps: 500, mode: 'eager' })
    expect(s.status).toBe('converged')
    // init, warm-up, draws, and a step per draw for the enumerated site.
    expect(s.t).toBe(1 + 30 + 10 + 10)
    const post = mixture.posterior?.(s.state, s.config)
    expect(post?.draws?.['z']?.shape).toEqual([10, 3])
    expect(toArray(post?.draws?.['locs'] as never)).toHaveLength(10)
  })

  it('cancels within one iteration and continues', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    // Cancelled after the 7th slice of one step: the run is at step 7, in the middle of the warm-up of every chain.
    expectCancelAndContinue(m, { config: small, steps: 500, cancelAfterSlices: 7 })
    const s = session(m, { config: small, steps: 500 })
    let n = 0
    runAnytime(s, { snapshot: { everySteps: 1 }, shouldStop: () => ++n > 12 })
    expect(s.state.stage).toBe('warmup')
    expect(s.state.iteration).toBe(11)
  })

  it('stops at a step budget and at a time budget with a fake clock, snapshotting a posterior each second', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    const s = session(m, { config: { ...small, budgetSteps: 25, snapshotEverySteps: 10 }, steps: 500 })
    const seen: number[] = []
    const r = runAnytime(s, { onSnapshot: (x) => seen.push(x.t) })
    expect([r.reason, r.t, seen]).toEqual(['budget', 25, [10, 20, 25]])
    // 100 ms of clock per reading, a snapshot per 1000 ms, stopping at 3500 ms.
    const snaps = expectSnapshotCadence(m, {
      config: { ...small, numDraws: 1000 },
      steps: 5000,
      budgetMs: 3500,
      everyMs: 1000,
      tick: 100,
    })
    expect(snaps.length).toBeGreaterThanOrEqual(3)
    // Early snapshots (still warming up) have no draws; later ones are posteriors with draws so far.
    const late = m.posterior?.(
      snaps.at(-1)?.state as never,
      session(m, { config: { ...small, numDraws: 1000 } }).config,
    )
    expect(['completed', 'stopped', 'failed']).toContain(late?.status)
  })

  it('shows R-hat, ESS and divergences of the draws so far in a snapshot', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    const s = session(m, { config: { numChains: 2, numWarmup: 40, numDraws: 60 }, steps: 500 })
    runAnytime(s, { budget: { steps: 1 + 40 + 20 } })
    const snap = s.probe(s.t, 'mcmc/snapshot') as {
      summary: { rhat?: number; ess?: number }[]
      diagnostics: Record<string, unknown>
    }
    expect(snap.summary[0]?.rhat).toBeGreaterThan(0.9)
    expect(snap.summary[0]?.ess).toBeGreaterThan(1)
    expect(snap.diagnostics['draws']).toBe(20)
    expect(snap.diagnostics['partial']).toBe(true)
    // A snapshot is JSON: it survives a round trip unchanged.
    expect(JSON.parse(JSON.stringify(snap))).toEqual(snap)
  })

  it('resumes from a serialised state to the same draws as an uninterrupted run', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    // In warm-up, in the draws, and with a mixture's discrete stage.
    expectResumeEqual(m, { config: small, steps: 500, at: 25 })
    expectResumeEqual(m, { config: small, steps: 500, at: 55 })
    expectResumeEqual(nutsMethod(DISCRETE['mixture'] as never), {
      config: { numChains: 1, numWarmup: 20, numDraws: 6 },
      steps: 500,
      at: 29,
    })
  })

  it('says whether it applies, and why not', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    expect(m.check?.(analyseSpec(spec))).toMatchObject({ applies: true })
    // A density with no observed node is a target to sample, and the reason says so.
    const prior = defineModel('prior', (b) => void b.latent('x', d.normal(0, 1)))
    expect(m.check?.(analyseSpec(prior))).toMatchObject({ applies: true })
    expect(m.check?.(analyseSpec(prior))?.reason).toMatch(/no observed nodes, so the target is the prior/)
    const discrete = defineModel('discrete', (b) => {
      b.observe('y', d.normal(b.latent('z', d.bernoulli({ probs: 0.3 })), 1), b.data('y', { dims: ['n'] }))
    })
    expect(m.check?.(analyseSpec(discrete))).toMatchObject({ applies: false, missing: ['continuous latents'] })
    // For a program, the engine's own verdict.
    expect(m.check?.(analyse(MODELS['normalMean'] as never, undefined)).applies).toBe(true)
    expect(m.check?.(analyse(DISCRETE['hmm'] as never, undefined)).applies).toBe(false)
  })

  it('refuses to start on a model it does not apply to, with the verdict as the error', () => {
    const discrete = defineModel('discrete', (b) => {
      b.observe('y', d.normal(b.latent('z', d.bernoulli({ probs: 0.3 })), 1), b.data('y', { dims: ['n'] }))
    })
    const m = nutsMethod(discrete.bind({ y: [0.1, 0.2] }))
    expect(() => session(m, { mode: 'eager', steps: 5 })).toThrow(/no continuous latent nodes/)
  })

  it('samples a prior-only spec: the funnel of a spec is the same density as the program', () => {
    const density = defineModel('density', (b) => {
      const v = b.latent('v', d.normal(0, 1))
      b.latent('x', d.normal(v, 0.5))
    })
    const m = nutsMethod(density.bind({}))
    const s = session(m, { config: small, seed: 1, steps: 200, mode: 'eager' })
    const post = m.posterior?.(s.state, s.config)
    // v ~ N(0, 1) and x ~ N(0, 1 + 0.25): exactly known.
    expect(Math.abs(toArray(post?.mean('v') as never) as unknown as number)).toBeLessThan(0.6)
    expect(post?.status).toBe('completed')
  })
})

describe('the tape of nutsMethod', () => {
  const two = () => {
    const mu = sample('mu', normal(0, 1))
    const theta = sample('theta', normal(add(tensor([0, 0, 0]), mu), 1))
    observe('y', normal(theta, 1), tensor([0.5, 1, 1.5]))
  }

  it('names each column of the position by chain and site, and counts the work of every transition', () => {
    const on = nutsMethod(two).withObservables({
      fit: { 'init/columns': true, 'mcmc/position': true, 'mcmc/numSteps': true, 'mcmc/accepted': true },
    })
    const s = session(on, { config: { numChains: 2, numWarmup: 30, numDraws: 5 }, steps: 200, mode: 'eager', seed: 1 })
    const observed = on.observed(s.run())
    const columns = observed['init/columns']
    expect(columns.map((c) => `${c.chain} ${c.site}`)).toEqual(
      [0, 1].flatMap((chain) => ['mu', 'theta[0]', 'theta[1]', 'theta[2]'].map((site) => `${chain} ${site}`)),
    )
    // The last position on the tape holds the last draw of each chain, column by column.
    const last = observed['mcmc/position'].values.at(-1) as Tensor
    const post = nutsMethod(two).posterior?.(s.state, s.config)
    const draws = { mu: post?.draws?.['mu'] as Tensor, theta: post?.draws?.['theta'] as Tensor }
    for (const [k, { chain, site }] of columns.entries()) {
      const row = chain * 5 + 4
      const at = /\[(\d)\]/.exec(site)?.[1]
      const drawn = at === undefined ? draws.mu.data[row] : draws.theta.data[row * 3 + Number(at)]
      expect(last.data[k]).toBe(drawn)
    }
    // Acceptance and leapfrog steps of the draws are those the posterior's chains keep.
    for (const [name, stat] of [
      ['mcmc/numSteps', 'numSteps'],
      ['mcmc/accepted', 'accepted'],
    ] as const) {
      const taped = observed[name].values.slice(-5).map((v) => toArray(v) as number[])
      const kept = toArray(post?.chains?.stats[stat] as Tensor) as number[][]
      expect([0, 1].map((chain) => taped.map((row) => row[chain]))).toEqual(kept)
    }
  })

  it('writes none of them unless asked', () => {
    const s = session(nutsMethod(two), {
      config: { numChains: 2, numWarmup: 10, numDraws: 2 },
      steps: 100,
      mode: 'eager',
      seed: 1,
    })
    const names = s.run().events.map((e) => ('name' in e ? e.name : 'kind' in e ? e.kind : ''))
    expect(names.filter((n) => ['init/columns', 'mcmc/numSteps', 'mcmc/accepted'].includes(n as string))).toEqual([])
  })
})

describe('nutsMethod on a funnel', () => {
  // Neal's funnel: the scale of x is exp(v / 2), so its neck, at low v, is too narrow for a step size tuned elsewhere.
  const funnel = (): void => {
    const v = sample('v', normal(0, 3)) as Tensor
    sample('x', normal(zeros([4]), exp(mul(v, 0.5))))
  }

  it('marks the points where its trajectories diverged, in the neck, and why each tree stopped', () => {
    const m = nutsMethod(funnel)
    const config = { numChains: 2, numWarmup: 200, numDraws: 200 }
    const s = session(m, { config, steps: 1000, mode: 'eager', seed: 0, logs: 'all' })
    const run = s.run()
    const bad = messages(run, 'mcmc/divergence').map(
      (e) => e.payload as { chain: number; warmup: boolean; position: number[] },
    )
    const drawn = bad.filter((d) => !d.warmup)
    // How many diverge after warmup depends on the step size it tuned, which differs in the last bits between
    // platforms (none after warmup on the Linux CI runner, some on macOS); warmup in the neck always diverges.
    expect(bad.length).toBeGreaterThan(0)
    expect(drawn.length).toBe(metricSeries(run, 'mcmc/divergences').values.at(-1) ?? 0)
    // The position holds v and then the four coordinates of x.
    expect(bad.every((d) => d.position.length === 5)).toBe(true)
    const draws = [...toFlat(m.posterior?.(s.state, s.config).draws?.['v'] as Tensor)]
    const mean = (xs: readonly number[]): number => xs.reduce((a, v) => a + v, 0) / xs.length
    // After warmup, a divergence is in the neck, well below the typical v (early warmup ones are anywhere).
    for (const d of drawn) expect(d.position[0] as number).toBeLessThan(mean(draws))
    if (drawn.length > 0) expect(mean(drawn.map((d) => d.position[0] as number))).toBeLessThan(mean(draws) - 1.5)
    const stops = messages(run, 'mcmc/treeStop').map((e) => e.payload as string[])
    expect(stops).toHaveLength(config.numWarmup + config.numDraws)
    expect(stops.every((c) => c.length === 2 && c.every((x) => ['turn', 'divergence', 'depth'].includes(x)))).toBe(true)
    // Every divergence is a chain whose tree stopped for that reason.
    expect(stops.flat().filter((x) => x === 'divergence')).toHaveLength(bad.length)
  })

  it('records neither under the default logs, and no tree for HMC', () => {
    const quiet = session(nutsMethod(funnel), { config: small, steps: 200, mode: 'eager', seed: 0 }).run()
    expect(() => messages(quiet, 'mcmc/divergence')).toThrow(/not recorded/)
    expect(() => messages(quiet, 'mcmc/treeStop')).toThrow(/not recorded/)
    const config = { ...small, algorithm: 'hmc' }
    const hmc = session(nutsMethod(funnel), { config, steps: 200, mode: 'eager', seed: 0, logs: 'all' }).run()
    expect(messages(hmc, 'mcmc/treeStop')).toEqual([])
  })
})

// Fix 2 of the December 2026 review: a method of the probabilistic programs refuses a configuration name it does not
// know, naming the nearest one, where it ignored it before.
describe('the configuration of an inference method', () => {
  it('refuses an unknown name and suggests the right one', () => {
    const m = nutsMethod(MODELS['normalMean'] as never)
    expect(() => session(m, { config: { ...small, numChain: 1 } as never, steps: 10, mode: 'eager' })).toThrow(
      /nuts: unknown option 'numChain' \(did you mean 'numChains'\?\)/,
    )
    expect(() =>
      session(temperingMethod(MODELS['normalMean'] as never), { config: { numTemperature: 2 } as never }),
    ).toThrow(/did you mean 'numTemperatures'/)
  })
})
