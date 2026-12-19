import { describe, expect, it, vi } from 'vitest'
import { reach1d, reachExpert, tabularExpert } from '../../testing/rl-offline.ts'
import { frozenLake } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { make, oneHotObservation } from '../rl/index.ts'
import { toFlat, treeLeaves, type Value } from '../tensor/index.ts'
import {
  type DecisionTransformerState,
  decisionTransformer,
  decisionTransformerAgent,
  decisionTransformerLearner,
  evaluateInContext,
} from './decision-transformer.ts'
import { collectDataset } from './offline.ts'

// Every matmul the model asks for through the tensor index, counted in multiply-adds (the forward passes only).
const counted = vi.hoisted(() => ({ macs: 0 }))
vi.mock('../tensor/index.ts', async (original) => {
  const actual = await original<typeof import('../tensor/index.ts')>()
  return {
    ...actual,
    matmul: (a: never, b: never): unknown => {
      const out = actual.matmul(a, b)
      counted.macs += actual.sizeOf(out.shape) * (actual.asTensor(a).shape.at(-1) ?? 1)
      return out
    },
  }
})

// The model's options; batchSize is the one-call fit's (the runner's), not the learner's or the agent's.
const model = { context: 4, embedding: 16, heads: 2, learningRate: 3e-3 } as const

describe('decision transformers', () => {
  it('conditioned on the best return, act like the successful episodes of a noisy dataset', { timeout: 60_000 }, () => {
    const env = make(frozenLake, { isSlippery: false }, { wrappers: [(e) => oneHotObservation(e as never) as never] })
    const data = collectDataset(env as never, tabularExpert(env as never, 0.99, 0.5), { episodes: 50 })
    const r = decisionTransformer(env as never, data, { ...model, batchSize: 16, steps: 150 })
    expect(r.state.targetReturn).toBe(1)
    expect(evaluateInContext(env as never, r.agent as never, { episodes: 2 }).meanReturn).toBe(1)
    expect(r.state.loss).toBeLessThan(1.2)
  })

  it('keeps the episode context and the return-to-go, and handles continuous actions', () => {
    const env = make(reach1d)
    const data = collectDataset(env, reachExpert(0.3), { episodes: 4 })
    const learner = decisionTransformerLearner<readonly number[], readonly number[]>(env as never, {
      ...model,
      embedding: 8,
    })
    let s = learner.init(key(0), data)
    expect(s.maxTimestep).toBe(10)
    for (let i = 0; i < 3; i++) s = learner.update(s, data.slice(0, 4), key(i))
    expect(Number.isFinite(s.loss)).toBe(true)
    const agent = decisionTransformerAgent<readonly number[], readonly number[]>(env as never, s, {
      ...model,
      embedding: 8,
      targetReturn: -2,
    })
    let c = agent.init(key(0))
    const t = data[0]
    if (t === undefined) throw new Error('no data')
    for (let i = 0; i < 6; i++) c = agent.learn(c, t, key(i))
    expect(c.history).toHaveLength(3)
    expect(c.t).toBe(6)
    expect(c.returnToGo).toBeCloseTo(-2 - 6 * t.reward, 12)
    const a = agent.act(c, t.observation, key(9))
    expect(a).toHaveLength(1)
    expect(Math.abs(a[0] ?? 2)).toBeLessThanOrEqual(1)
    expect(agent.learn(c, { ...t, truncated: true }, key(0)).history).toHaveLength(0)
  })
})

describe('decision transformer speed: what the training step computes', () => {
  const env = make(frozenLake, { isSlippery: false }, { wrappers: [(e) => oneHotObservation(e as never) as never] })
  const data = collectDataset(env as never, tabularExpert(env as never, 0.99, 0.5), { episodes: 12 })
  // The learner's options; each update below takes a batch of 16 rows itself (batchSize is the runner's option).
  const options = { context: 4, embedding: 16, heads: 2, layers: 2, learningRate: 3e-3 } as const

  const train = (extra: object, steps = 3): DecisionTransformerState => {
    const learner = decisionTransformerLearner(env as never, { ...options, ...extra })
    let s = learner.init(key(0), data)
    for (let i = 0; i < steps; i++) s = learner.update(s, data.slice(0, 16), key(i))
    return s
  }
  const forwardMacs = (extra: object): number => {
    const learner = decisionTransformerLearner(env as never, { ...options, ...extra })
    const s = learner.init(key(0), data)
    counted.macs = 0
    learner.update(s, data.slice(0, 16), key(0))
    return counted.macs
  }

  it('computing the last block at the state tokens only gives the same training as computing every token', () => {
    const fast = train({})
    const full = train({ lastBlockAtStatesOnly: false })
    expect(fast.loss).toBeCloseTo(full.loss, 10)
    // Every parameter of the model, leaf by leaf, after the same three updates.
    const a = treeLeaves(fast.params)
    const b = treeLeaves(full.params)
    expect(a.length).toBe(b.length)
    expect(a.length).toBeGreaterThan(20)
    for (const [i, leaf] of a.entries()) {
      const mine = toFlat(leaf)
      const theirs = toFlat(b[i] as Value)
      for (const [j, v] of mine.entries()) expect(v).toBeCloseTo(theirs[j] as number, 8)
    }
  })

  it('performs fewer multiply-adds in the forward pass, by the share of the last block the other tokens would take', () => {
    const fast = forwardMacs({})
    const full = forwardMacs({ lastBlockAtStatesOnly: false })
    expect(fast).toBeLessThan(full)
    // Two blocks of three tokens per step: the last block does a third of its token work, so the forward saving is
    // about a third of one block of two (a sixth of the blocks, a little less with the embeddings and the head).
    expect(fast / full).toBeLessThan(0.9)
    expect(fast / full).toBeGreaterThan(0.6)
  })

  it('does not pay for the length of the longest episode: the timestep embedding is a lookup, not a one-hot product', () => {
    const short = forwardMacs({ maxTimestep: 8 })
    const long = forwardMacs({ maxTimestep: 4000 })
    expect(long).toBe(short)
  })

  it('still reads timesteps beyond the table as its last row, and refuses nothing it accepted before', () => {
    const s = train({ maxTimestep: 2 })
    expect(Number.isFinite(s.loss)).toBe(true)
  })
})
