import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { choice, dict, int, real, type SpaceValue } from '../space/index.ts'
import { iterate, observedRun, recorder, runAlgorithm } from '../trace/index.ts'
import {
  createStudy,
  defaultGamma,
  functionObjective,
  type TpeState,
  tpeAlgorithm,
  tpeChannels,
  tpeProposal,
  tpeSampler,
  tune,
} from './index.ts'

const quadratic = (p: SpaceValue): number => {
  const { x, y } = p as { x: number; y: number }
  return (x - 1) ** 2 + (y + 2) ** 2
}
const plane = dict({ x: real(-5, 5), y: real(-5, 5) })

function trapezoid(x: readonly number[], f: readonly number[]): number {
  let s = 0
  for (let i = 1; i < x.length; i++) s += 0.5 * ((f[i] ?? 0) + (f[i - 1] ?? 0)) * ((x[i] ?? 0) - (x[i - 1] ?? 0))
  return s
}

describe('tpeAlgorithm on a loss that is not a number', () => {
  const half = (p: SpaceValue): number => ((p as number) > 0.6 ? Number.NaN : ((p as number) - 0.3) ** 2)

  it('passes over it, counts it and keeps it out of the model', () => {
    const { state, status } = runAlgorithm(tpeAlgorithm(half, real(0, 1)), { maxSteps: 40, seed: 0 })
    expect(status).toBe('completed')
    expect(state.best).toBeLessThan(0.01)
    expect(state.incumbent).toBeLessThanOrEqual(0.6)
    const lost = state.losses.filter(Number.isNaN).length
    expect(lost).toBeGreaterThan(0)
    expect(state.tally).toEqual({ succeeded: 40 - lost, nan: lost })
    expect(state.good.every((g, i) => !g || !Number.isNaN(state.losses[i]))).toBe(true)
    expect(Number.isNaN(state.threshold)).toBe(false)
  })

  it('ends diverged when no loss is a number', () => {
    const { state, status } = runAlgorithm(
      tpeAlgorithm(() => Number.NaN, real(0, 1)),
      { maxSteps: 15, seed: 0 },
    )
    expect([status, state.best, state.incumbent]).toEqual(['diverged', Number.POSITIVE_INFINITY, undefined])
    expect(state.tally).toEqual({ succeeded: 0, nan: 15 })
  })
})

describe('tpeAlgorithm', () => {
  it('draws at random for the start-up trials, then models the good and bad groups', () => {
    const states: TpeState[] = Array.from(
      iterate(tpeAlgorithm(quadratic, plane), { maxSteps: 12, seed: 0 }),
      (s) => s.state,
    )
    expect(states.slice(0, 10).every((s) => s.random && s.marginals.length === 0)).toBe(true)
    const s = states[10] as TpeState
    expect(s.random).toBe(false)
    expect(s.good.filter(Boolean)).toHaveLength(defaultGamma(10))
    // The good group is the gamma(n) smallest losses, and the threshold is the largest of them.
    const sorted = [...s.losses].sort((a, b) => a - b)
    expect(s.threshold).toBe(sorted[defaultGamma(10) - 1])
    expect(s.losses.filter((_, i) => s.good[i]).every((v) => v <= s.threshold)).toBe(true)
    expect(s.candidates).toHaveLength(24)
    expect(s.scores).toHaveLength(24)
    // The next configuration is the candidate with the largest score.
    const top = s.scores.indexOf(Math.max(...s.scores))
    expect(s.next).toEqual(s.candidates[top])
  })

  it('gives densities that integrate to one along each parameter, and their ratio', () => {
    const { state } = runAlgorithm(tpeAlgorithm(quadratic, plane), { maxSteps: 15, seed: 1 })
    expect(state.marginals.map((m) => m.path)).toEqual(['x', 'y'])
    for (const m of state.marginals) {
      expect(trapezoid(m.at, m.good)).toBeCloseTo(1, 2)
      expect(trapezoid(m.at, m.bad)).toBeCloseTo(1, 2)
      expect(m.ratio.every((r, i) => Math.abs(r - (m.good[i] ?? 0) / (m.bad[i] ?? 1)) < 1e-12)).toBe(true)
    }
  })

  it('gives masses on the options of a choice and on the integers of a range', () => {
    const space = dict({ k: int(1, 6), act: choice(['relu', 'tanh', 'gelu']) })
    const f = (p: SpaceValue): number => {
      const { k, act } = p as { k: number; act: string }
      return (k - 3) ** 2 + (act === 'tanh' ? 0 : 1)
    }
    const { state } = runAlgorithm(tpeAlgorithm(f, space, { nStartupTrials: 5 }), { maxSteps: 8, seed: 2 })
    const [k, act] = state.marginals
    expect(k?.at).toEqual([1, 2, 3, 4, 5, 6])
    expect(act?.at).toEqual([0, 1, 2])
    for (const m of [k, act]) expect((m?.good ?? []).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10)
  })

  it('takes the configurations of the TPE sampler', () => {
    const alg = tpeAlgorithm(quadratic, plane, { nStartupTrials: 4 })
    const { state } = runAlgorithm(alg, { maxSteps: 6, seed: 3 })
    const trials = state.observations.map((params, number) => ({
      number,
      params,
      state: 'complete' as const,
      values: [state.losses[number] as number],
      intermediate: [],
      source: 'x',
    }))
    const study = createStudy(plane, { trials })
    const k = key(9)
    expect(tpeProposal(study, k, { nStartupTrials: 4 })?.params).toEqual(
      tpeSampler({ nStartupTrials: 4 }).ask(study, k),
    )
  })

  it('minimises a quadratic about as well as a study with the TPE sampler', () => {
    const { state } = runAlgorithm(tpeAlgorithm(quadratic, plane), { maxSteps: 80, seed: 0 })
    expect(state.best).toBeLessThan(0.5)
    const study = tune(functionObjective(quadratic), plane, { sampler: tpeSampler(), nTrials: 80, seed: 0 })
    expect(study.best?.values[0] ?? 9).toBeLessThan(0.5)
  })
})

describe('the configurations tried on the tape of tpeAlgorithm', () => {
  const space = dict({ x: real(-5, 5), y: int(-3, 3), kind: choice(['a', 'b']) })
  const loss = (p: SpaceValue): number => {
    const { x, y, kind } = p as { x: number; y: number; kind: string }
    return (x - 1) ** 2 + y ** 2 + (kind === 'a' ? 0 : 1)
  }

  it('are one per step, in order, and give the losses on the tape again', () => {
    const { observed, state } = observedRun(tpeAlgorithm(loss, space, { nStartupTrials: 3 }), tpeChannels, 'all', {
      maxSteps: 8,
      seed: 0,
    })
    expect(observed.params.values).toEqual(state.observations)
    expect(Array.from(observed.params.steps.data)).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
    // The loss metric at step 0 is NaN: nothing has been tried yet.
    const losses = Array.from(observed.loss.values.data).slice(1)
    expect(observed.params.values.map((p) => loss(p as SpaceValue))).toEqual(losses)
  })

  it('stay off a tape that does not ask for them', () => {
    const rec = recorder()
    runAlgorithm(tpeAlgorithm(loss, space), { maxSteps: 3, seed: 0, tracer: rec })
    expect(rec.events.filter((e) => e.type === 'message')).toEqual([])
  })
})
