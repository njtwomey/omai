import { describe, expect, it } from 'vitest'
import { cases as clusterCases } from '../../testing/observables-cluster-cases.ts'
import { cases as learnCases } from '../../testing/observables-learn-cases.ts'
import { cases as linearCases } from '../../testing/observables-linear-cases.ts'
import { cases as mixtureCases } from '../../testing/observables-mixture-cases.ts'
import { cases as networksCases } from '../../testing/observables-networks-cases.ts'
import { cases as nnCases } from '../../testing/observables-nn-cases.ts'
import { OmaiError } from '../base/index.ts'
import { key } from '../random/index.ts'
import { dict } from '../space/index.ts'
import { type Algorithm, runAlgorithm } from './algorithm.ts'
import { checkpointEvery, seek } from './checkpoint.ts'
import type { ObservableCase } from './observables.ts'
import { decodeState, encodeState } from './serialise.ts'
import { defineMethod, type Session, session } from './session.ts'
import { recorder } from './tracer.ts'

// The sessions that had no serialise of their own (pass 1, F3): under the default past they could not seek, fork or probe
// a past step. With the generic codec as the default they checkpoint like any other.
const withoutCodec: readonly (readonly [readonly ObservableCase[], readonly string[]])[] = [
  [clusterCases, ['miniBatchKMeans']],
  [learnCases, ['puClassifier', 'labelProportionClassifier', 'entropyMinimisation', 'meanMapClassifier']],
  [
    networksCases,
    [
      'metricEncoder',
      'fewShotNetwork',
      'dualEncoder',
      'semiSupervisedClassifier',
      'federatedClassifier',
      'continualClassifier',
    ],
  ],
  [linearCases, ['ransacRegressor']],
  [mixtureCases, ['dirichletProcessMixture']],
  [nnCases, ['truncatedBpttAlgorithm']],
]

const chosen = withoutCodec.flatMap(([table, ids]) =>
  ids.map((id) => {
    const found = table.find((c) => c.id === id)
    if (found === undefined) throw new Error(`no case ${id}`)
    return found
  }),
)

// A session of a case, as the observability check opens it, with the default past.
function open(c: ObservableCase): Session<unknown> {
  const s = c.subject
  if (s.type === 'method')
    return session(s.make(), { ...(s.config === undefined ? {} : { config: s.config }), steps: c.steps, key: key(3) })
  if (s.type === 'estimator') {
    const made = s.make().session?.(s.data, { steps: c.steps, key: key(3) })
    if (made !== undefined) return made as Session<unknown>
  }
  throw new Error(`${c.id} has no session`)
}

describe('the generic codec is the default: sessions that gave no serialise seek and fork', () => {
  it.each(chosen.map((c) => [c.id, c] as const))('%s', (_, c) => {
    const s = open(c)
    s.advance()
    expect(s.algorithm.serialise).toBeUndefined()
    expect(s.t).toBeGreaterThanOrEqual(2)
    const encode = (state: unknown): unknown => encodeState(s.algorithm, state)
    for (const k of [1, Math.floor(s.t / 2)]) {
      const fresh = open(c)
      fresh.advance({ steps: k })
      expect(encode(s.stateAt(k))).toEqual(encode(fresh.state))
      const fork = s.fork(k)
      fork.advance()
      expect([fork.t, fork.status]).toEqual([s.t, s.status])
      expect(encode(fork.state)).toEqual(encode(s.state))
    }
  })
})

describe('a state the generic codec cannot carry', () => {
  const tally: Algorithm<{ readonly seen: Map<number, number> }> = {
    name: 'tally',
    config: {},
    init: () => ({ seen: new Map<number, number>() }),
    step: (s, ctx) => ({ seen: new Map([...s.seen, [ctx.t, ctx.t * 2]]) }),
  }
  const method = defineMethod({ name: 'tally', config: dict({}), make: () => tally, contract: {} })

  it('fails when a session with a past makes its first state, naming the algorithm', () => {
    const s = session(method, { steps: 4 })
    expect(() => s.advance()).toThrow(/tally: its state cannot be checkpointed by the generic codec/)
  })

  it('runs in a session without a past', () => {
    const s = session(method, { steps: 4, past: false })
    s.advance()
    expect([s.t, s.state.seen.size]).toEqual([4, 4])
    expect(s.stateAt(2).seen.size).toBe(2)
  })

  it('runs on its own with no checkpoints, though its policy asks for them: only a session with a past promises to seek', () => {
    const rec = recorder()
    expect(runAlgorithm(tally, { maxSteps: 3, tracer: rec, policy: checkpointEvery(2) }).state.seen.size).toBe(3)
    expect(rec.run().events.filter((e) => e.type === 'checkpoint')).toEqual([])
    expect(() => seek(tally, rec.run(), 2, { seed: 0 })).toThrow(OmaiError)
  })

  it('checkpoints with a codec of its own', () => {
    const own: Algorithm<{ readonly seen: Map<number, number> }> = {
      ...tally,
      serialise: (s) => [...s.seen],
      deserialise: (j) => ({ seen: new Map(j as [number, number][]) }),
    }
    const s = session(defineMethod({ name: 'tally', config: dict({}), make: () => own, contract: {} }), { steps: 4 })
    s.advance()
    expect([...s.stateAt(2).seen]).toEqual([
      [0, 0],
      [1, 2],
    ])
  })
})

describe('encodeState and decodeState', () => {
  it('refuse to decode what an algorithm serialised its own way and does not deserialise', () => {
    const half: Algorithm<number> = { name: 'half', config: {}, init: () => 1, step: (s) => s, serialise: (s) => [s] }
    expect(encodeState(half, 3)).toEqual([3])
    expect(() => decodeState(half, [3])).toThrow(/half serialises its states its own way/)
  })
})
