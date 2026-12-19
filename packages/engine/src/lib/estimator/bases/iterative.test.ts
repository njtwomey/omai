import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { dict, real } from '../../space/index.ts'
import { asTensor, full, type Tensor, type TensorLike, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  channels,
  Log,
  messages,
  metricSeries,
  policies,
  type RunEvent,
  scalar,
  stateFromJson,
  stateToJson,
  subRun,
} from '../../trace/index.ts'
import type { LearnData } from '../estimator.ts'
import { iterative } from './_iterative.ts'
import type { IterativeParticular } from './iterative.ts'

interface MeanState {
  readonly i: number
  readonly m: number
}

type MeanVerbs = { readonly predict: (x: TensorLike) => Tensor }

/** The mean of the targets, found by averaging one more row per step: a toy solver with channels and a serialiser. */
function meanAlgorithm(data: LearnData, shrink: number): Algorithm<MeanState> {
  const y = toFlat(asTensor(data.y ?? []))
  return {
    name: 'mean',
    config: { shrink },
    schema: channels({ metrics: { mean: { description: 'the running mean' }, seen: { description: 'rows seen' } } }),
    init: () => ({ i: 0, m: 0 }),
    step: (s, ctx) => {
      const m = s.m + ((y[s.i] ?? 0) - s.m) / (s.i + 1)
      ctx.log('extra/gap', Math.abs(m - s.m))
      return { i: s.i + 1, m: m * (1 - shrink) }
    },
    done: (s) => (s.i >= y.length ? 'converged' : undefined),
    observe: (s) => ({ metrics: { mean: s.m, seen: s.i } }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MeanState,
  }
}

const constant = (p: { readonly mean: number }): MeanVerbs => ({
  predict: (x) => full([asTensor(x).shape[0] ?? 0], p.mean),
})

const meanParticular = (): IterativeParticular<{ shrink: number }, MeanState, { mean: number }, MeanVerbs> => ({
  name: 'running-mean',
  kind: 'regressor',
  defaults: { shrink: 0 },
  hyperSpace: (h) => dict({ shrink: real(0, 0.5, { default: h.shrink }) }),
  algorithm: (data, h) => meanAlgorithm(data, h.shrink),
  params: (s) => ({ mean: s.m }),
  verbs: constant,
  contract: () => ({ 'extra/gap': scalar({ description: 'how far the mean moved' }) }),
  logs: { 'solver/mean': Log() },
})

const mean = iterative(meanParticular())

const data: LearnData = {
  x: [
    [0, 0],
    [1, 1],
    [2, 0],
    [3, 1],
  ],
  y: [1, 2, 6, 3],
}

describe('the iterative base', () => {
  it('fits by running the algorithm as a session, with the solver’s channels as solver/ paths', () => {
    const fitted = mean.fit(data)
    expect(fitted.params).toEqual({ mean: 3 })
    expect(toFlat(fitted.predict([[9, 9]]))).toEqual([3])
    expect(metricSeries(fitted.run, 'solver/mean').values).toEqual([0, 1, 1.5, 3, 3])
    expect(metricSeries(fitted.run, 'solver/seen').values).toEqual([])
    expect(fitted.exposition).toEqual([])
  })

  it('keeps nothing when explain is off, and everything asked for otherwise', () => {
    // A fit keeps a tape whatever it is asked to keep: with nothing on, its run and how it ended.
    expect(mean.fit(data, { explain: false }).run.events.map((e) => e.type)).toEqual(['run', 'end'])
    const fitted = mean.fit(data, { logs: { 'extra/gap': Log(), 'fit/iteration/end': Log() } })
    expect(metricSeries(fitted.run, 'extra/gap').values).toEqual([1, 0.5, 1.5, 0])
    // An event fired during step t is stamped t, like anything logged during that step.
    expect(messages(fitted.run, 'fit/iteration/end').map((m) => m.step)).toEqual([0, 1, 2, 3])
  })

  it('says what data it was given on the run event, and keeps inner runs when the session is asked to', () => {
    const starts = (s: { run(): { readonly events: readonly { readonly type: string }[] } }): RunEvent[] =>
      s.run().events.filter((e): e is RunEvent => e.type === 'run')
    const first = starts(mean.session(data, { key: key(1), mode: 'eager' }))[0]
    expect(first?.data).toEqual({ shape: { x: [4, 2], y: [4] } })
    // A fit that runs a solver inside each of its steps.
    const tiny: Algorithm<number> = { name: 'tiny', config: {}, init: () => 0, step: (s) => s + 1 }
    const nested = iterative<{ shrink: number }, MeanState, { mean: number }, MeanVerbs>({
      name: 'nested-mean',
      kind: 'regressor',
      defaults: { shrink: 0 },
      hyperSpace: (h) => dict({ shrink: real(0, 0.5, { default: h.shrink }) }),
      algorithm: (d, h) => {
        const own = meanAlgorithm(d, h.shrink)
        return {
          ...own,
          step: (s, ctx) => {
            subRun(ctx, tiny, { maxSteps: 1 })
            return own.step(s, ctx)
          },
        }
      },
      params: (s) => ({ mean: s.m }),
      verbs: constant,
      contract: () => ({ 'extra/gap': scalar({ description: 'how far the mean moved' }) }),
    })
    expect(starts(nested.session(data, { key: key(1), mode: 'eager', inner: 'off' }))).toHaveLength(1)
    expect(starts(nested.session(data, { key: key(1), mode: 'eager', inner: policies.debug })).length).toBeGreaterThan(
      1,
    )
  })

  it('exposes the method and a live session with the kind’s probes', () => {
    const m = mean.method(data)
    expect(Object.keys(m.config.spaces)).toEqual(['shrink'])
    const s = mean.session(data, { key: key(1), logs: 'all' })
    expect(s.t).toBe(0)
    s.advance({ steps: 2 })
    expect(s.probe(2, 'model/params')).toEqual({ mean: 1.5 })
    expect(s.probe(1, 'model/predictions')).toEqual([1, 1, 1, 1])
    const surface = s.probe(2, 'model/decision-surface', { resolution: 4 }) as { readonly kind: string }
    expect(surface.kind).toBe('decisionSurface')
    expect(Object.keys(s.contract)).toContain('solver/mean')
    expect(Object.keys(s.contract)).toContain('extra/gap')
  })

  it('gives the fitted value at any reached step through the checkpoints, agreeing with fit at the head', () => {
    const s = mean.session(data, { key: key(1) })
    s.advance({ steps: 3 })
    // Only step 0 is checkpointed on a four-step run, so an earlier step is re-run from there.
    const early = s.fittedAt(2)
    expect(early.params).toEqual({ mean: 1.5 })
    expect(early.kind).toBe('regressor')
    expect(toFlat(early.predict([[9, 9]]))).toEqual([1.5])
    expect(s.fittedAt(3).params).toEqual({ mean: 3 })
    expect(() => s.fittedAt(4)).toThrow(/not been reached/)
    s.advance()
    expect(s.fittedAt(s.t).params).toEqual(mean.fit(data, { key: key(1) }).params)
    expect(s.fork(1).fittedAt(1).params).toEqual({ mean: 1 })
  })

  it('fits without checkpoints: the tape of a session with a past, less its checkpoints', () => {
    const fitted = mean.fit(data, { key: key(1) })
    const s = mean.session(data, { key: key(1), mode: 'eager' })
    expect(s.run().events.some((e) => e.type === 'checkpoint')).toBe(true)
    expect(fitted.run.events).toEqual(s.run().events.filter((e) => e.type !== 'checkpoint'))
    expect(fitted.params).toEqual(s.fittedAt(s.t).params)
    // A session without a past gives an earlier step by replaying from the start.
    const bare = mean.session(data, { key: key(1), mode: 'eager', past: false })
    expect(bare.run().events.some((e) => e.type === 'checkpoint')).toBe(false)
    expect([bare.fittedAt(2).params, bare.fittedAt(0).params]).toEqual([{ mean: 1.5 }, { mean: 0 }])
  })

  it('takes hyperparameter changes through with() and runs restarts', () => {
    const shrunk = mean.with({ shrink: 0.5 })
    expect(shrunk.fit(data).params.mean).toBeLessThan(3)
    const restarted = iterative<Record<string, never>, MeanState, { mean: number }, MeanVerbs>({
      name: 'restarted',
      kind: 'regressor',
      defaults: {},
      algorithm: (d, _h, k) => ({ ...meanAlgorithm(d, 0), init: () => ({ i: 0, m: k.words[0] % 7 }) }),
      params: (s) => ({ mean: s.m }),
      verbs: constant,
      // The algorithm logs `extra/gap`: a path the contract lacks is an error in a session, not a silent drop.
      contract: () => ({ 'extra/gap': scalar({ description: 'how far the mean moved' }) }),
      restarts: { count: () => 3, better: (a, b) => a.m > b.m },
    })
    expect(restarted.fit(data).params.mean).toBe(3)
  })
})

describe('the algorithm of a fit is built once', () => {
  const built: string[] = []
  /** The running mean again, noting the key of each build of its algorithm. */
  const counted = iterative<{ shrink: number }, MeanState, { mean: number }, MeanVerbs>({
    name: 'counted-mean',
    kind: 'regressor',
    defaults: { shrink: 0 },
    hyperSpace: (h) => dict({ shrink: real(0, 0.5, { default: h.shrink }) }),
    algorithm: (d, h, k) => {
      built.push(k.words.join(','))
      return meanAlgorithm(d, h.shrink)
    },
    params: (s) => ({ mean: s.m }),
    verbs: constant,
    contract: () => ({ 'extra/gap': scalar({ description: 'how far the mean moved' }) }),
    // The default subscription must resolve against the contract the one build gave.
    logs: { 'solver/mean': Log(), 'extra/gap': Log() },
  })
  // The builds are kept per data object, so each test reads its own.
  const fresh = (): LearnData => ({ ...data })

  it('once for a fit, which the contract and the session share', () => {
    built.length = 0
    const fitted = counted.fit(fresh(), { key: key(1) })
    expect(fitted.params).toEqual({ mean: 3 })
    expect(built).toHaveLength(1)
  })

  it('once for a session with its seeks, fitted values and forks, and not at all for the method alone', () => {
    built.length = 0
    const d = fresh()
    counted.method(d)
    expect(built).toHaveLength(0)
    const s = counted.session(d, { key: key(2) })
    s.advance()
    expect(s.fittedAt(2).params).toEqual({ mean: 1.5 })
    expect(s.fork(1).fittedAt(1).params).toEqual({ mean: 1 })
    expect(built).toHaveLength(1)
  })

  it('once for each restart, which has a key of its own', () => {
    built.length = 0
    const restarted = counted.with({ shrink: 0 })
    expect(restarted.fit(fresh(), { key: key(3) }).params).toEqual({ mean: 3 })
    expect(built).toHaveLength(1)
    const three = iterative<{ shrink: number }, MeanState, { mean: number }, MeanVerbs>({
      name: 'counted-restarts',
      kind: 'regressor',
      defaults: { shrink: 0 },
      algorithm: (d, h, k) => {
        built.push(k.words.join(','))
        return meanAlgorithm(d, h.shrink)
      },
      params: (s) => ({ mean: s.m }),
      verbs: constant,
      contract: () => ({ 'extra/gap': scalar({ description: 'how far the mean moved' }) }),
      restarts: { count: () => 3, better: (a, b) => a.m > b.m },
    })
    built.length = 0
    three.fit(fresh(), { key: key(3) })
    expect(built).toHaveLength(3)
    expect(new Set(built).size).toBe(3)
  })
})

describe('options declared on the particular', () => {
  const declared = { ...meanParticular(), name: 'declared-mean', options: {} }
  it('check the hyperparameters an estimator is made with, naming the nearest option', () => {
    expect(() => iterative(declared, { shrink: 0, shrnk: 0.1 } as { shrink: number })).toThrow(/declared-mean.*shrink/)
  })

  it('are kept under the estimator’s own name, so with (what a clone calls) checks the same way', () => {
    const est = iterative(declared)
    expect(est.with({ shrink: 0.2 }).hyper.shrink).toBe(0.2)
    expect(() => est.with(JSON.parse('{ "shrnk": 0.2 }'))).toThrow(/declared-mean.*shrink/)
    expect(() => est.with(JSON.parse('{ "shrink": "half" }'))).toThrow(/option 'shrink' takes a number/)
  })
})
