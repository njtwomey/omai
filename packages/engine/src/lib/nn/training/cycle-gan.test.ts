import { describe, expect, it } from 'vitest'
import { adam, sgd } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  arange,
  concat,
  full,
  mul,
  ones,
  reshape,
  type Tensor,
  tensor,
  toArray,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import {
  decodeState,
  encodeState,
  metricSeries,
  policies,
  recorder,
  runAlgorithm,
  tensorSeries,
} from '../../trace/index.ts'
import { mlp } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Module } from '../module/module.ts'
import { type CycleGanOptions, cycleGanAlgorithm, updateReplayPool } from './cycle-gan.ts'

/** A bias-free linear map with the given `[out, in]` weights. */
const linearWith = (rows: number[][]): Linear =>
  new Linear(rows[0]?.length ?? 0, rows.length, { bias: false }).setParams({ weight: tensor(rows) })

const frozen = <M extends Module<Value, Value>>(m: M): M => m.requiresGrad(false)

/** Constant samples: a = (1, 1) in domain A and b = (3, 0) in domain B. */
const sampleA = (n: number): Value => full([n, 2], 1)
const sampleB = (n: number): Value => mul(ones([n, 1]), tensor([[3, 0]]))

const options = (extra: Partial<CycleGanOptions> = {}): CycleGanOptions => ({
  // G_AB doubles, G_BA is the identity: the cycle A -> B -> A doubles a, the cycle B -> A -> B doubles b.
  generatorAB: frozen(
    linearWith([
      [2, 0],
      [0, 2],
    ]),
  ),
  generatorBA: frozen(
    linearWith([
      [1, 0],
      [0, 1],
    ]),
  ),
  discriminatorB: frozen(linearWith([[0.5, 0.25]])),
  discriminatorA: frozen(linearWith([[1, 0]])),
  sampleA,
  sampleB,
  optimizers: { generator: sgd({ learningRate: 0 }), discriminator: sgd({ learningRate: 0 }) },
  batchSize: 4,
  rounds: 1,
  historySize: 0,
  ...extra,
})

describe('cycleGanAlgorithm tape and losses in closed form', () => {
  it('logs the cycle errors of known maps: |2a - a| summed over the features, and |2b - b|', () => {
    const rec = recorder()
    runAlgorithm(cycleGanAlgorithm(options()), { maxSteps: 1, seed: 0, tracer: rec })
    expect(metricSeries(rec.run(), 'cycle/errorA').values).toEqual([2])
    expect(metricSeries(rec.run(), 'cycle/errorB').values).toEqual([3])
  })

  it('has zero cycle error for generators that are inverse to each other', () => {
    const rec = recorder()
    const alg = cycleGanAlgorithm(
      options({
        generatorBA: frozen(
          linearWith([
            [0.5, 0],
            [0, 0.5],
          ]),
        ),
      }),
    )
    runAlgorithm(alg, { maxSteps: 1, seed: 0, tracer: rec })
    expect(metricSeries(rec.run(), 'cycle/errorA').values).toEqual([0])
    expect(metricSeries(rec.run(), 'cycle/errorB').values).toEqual([0])
  })

  it('the generator losses are the least-squares adversarial term plus the weighted cycle (and identity) errors', () => {
    // Learning rate 0 keeps the parameters, so the recorded losses are those of the initial maps.
    const trainable = () => ({
      generatorAB: linearWith([
        [2, 0],
        [0, 2],
      ]),
      generatorBA: linearWith([
        [1, 0],
        [0, 1],
      ]),
    })
    const plain = runAlgorithm(cycleGanAlgorithm(options({ ...trainable() })), { maxSteps: 1, seed: 0 }).state
    // G_AB: D_B(G_AB(a)) = D_B(2, 2) = 1.5, loss 0.5 (1.5 - 1)^2 = 0.125, plus 10 (2 + 3).
    expect(plain.losses['generatorAB']).toBeCloseTo(0.125 + 50, 12)
    // G_BA: D_A(G_BA(b)) = D_A(3, 0) = 3, loss 0.5 (3 - 1)^2 = 2, plus 10 (2 + 3).
    expect(plain.losses['generatorBA']).toBeCloseTo(2 + 50, 12)
    const withIdentity = runAlgorithm(cycleGanAlgorithm(options({ ...trainable(), identityWeight: 0.5 })), {
      maxSteps: 1,
      seed: 0,
    }).state
    // G_AB should leave a sample of B alone: |2b - b| = 3, weight 0.5 * 10; G_BA leaves a alone already.
    expect(withIdentity.losses['generatorAB']).toBeCloseTo(0.125 + 50 + 15, 12)
    expect(withIdentity.losses['generatorBA']).toBeCloseTo(2 + 50, 12)
  })

  it('the discriminator losses are the least-squares terms on real and generated samples', () => {
    const state = runAlgorithm(
      cycleGanAlgorithm(options({ discriminatorA: linearWith([[1, 0]]), discriminatorB: linearWith([[0.5, 0.25]]) })),
      { maxSteps: 1, seed: 0 },
    ).state
    // D_A: real a = (1, 1) gives 1 and the generated G_BA(b) = (3, 0) gives 3: 0.5 ((1 - 1)^2 + 3^2) = 4.5.
    expect(state.losses['discriminatorA']).toBeCloseTo(4.5, 12)
    // D_B: real b = (3, 0) gives 1.5 and the generated G_AB(a) = (2, 2) gives 1.5: 0.5 ((1.5 - 1)^2 + 1.5^2) = 1.25.
    expect(state.losses['discriminatorB']).toBeCloseTo(1.25, 12)
  })

  it('updates each player once per round, in the order of the paper, and frozen generators stay put', () => {
    const alg = cycleGanAlgorithm(
      options({
        discriminatorA: mlp([2, 4, 1], { key: key(0) }),
        discriminatorB: mlp([2, 4, 1], { key: key(1) }),
        optimizers: { generator: adam({ learningRate: 0.01 }), discriminator: adam({ learningRate: 0.01 }) },
        rounds: 3,
      }),
    )
    const { state } = runAlgorithm(alg, { maxSteps: 3, seed: 0 })
    expect(state.updates).toEqual({ discriminatorA: 3, discriminatorB: 3, generatorAB: 0, generatorBA: 0 })
    expect(state.round).toBe(3)
  })

  it('logs translated samples of a fixed batch', () => {
    const rec = recorder()
    const policy = {
      ...policies.minimal,
      metrics: true,
      tensors: true,
      roles: ['output' as const],
      detail: 'full' as const,
    }
    runAlgorithm(cycleGanAlgorithm(options({ evalBatch: 5 })), { maxSteps: 1, seed: 0, tracer: rec, policy })
    const ab = tensorSeries(rec.run(), 'cycle/translatedAB')[0]
    expect(ab?.shape).toEqual([5, 2])
    expect(ab?.values).toEqual(toArray(full([10], 2)))
    // G_BA is the identity: the batch of B comes back unchanged.
    expect(tensorSeries(rec.run(), 'cycle/translatedBA')[0]?.values).toEqual([3, 0, 3, 0, 3, 0, 3, 0, 3, 0])
  })

  it('rejects a batch size or a history size that is not a count', () => {
    expect(() => cycleGanAlgorithm(options({ batchSize: 0 }))).toThrow(/batchSize/)
    expect(() => cycleGanAlgorithm(options({ historySize: -1 }))).toThrow(/historySize/)
  })
})

describe('the replay pool', () => {
  const rows = (n: number, start: number): Tensor =>
    concat([reshape(arange(start, start + n), [n, 1]), zeros([n, 1])], 1) as Tensor
  const first = (t: Tensor): number[] => (toArray(t) as number[][]).map((r) => r[0] as number)

  it('fills with the new samples up to its size and then holds that many', () => {
    const a = updateReplayPool(null, rows(3, 0), 5, key(0))
    expect(first(a)).toEqual([0, 1, 2])
    const b = updateReplayPool(a, rows(3, 10), 5, key(1))
    expect(first(b)).toEqual([0, 1, 2, 10, 11])
    const c = updateReplayPool(b, rows(3, 20), 5, key(2))
    expect(c.shape).toEqual([5, 2])
  })

  it('a full pool keeps rows of the old pool and takes new ones, a slot at a time', () => {
    const pool = rows(4, 0)
    const fresh = rows(6, 100)
    for (let k = 0; k < 6; k++) {
      const next = first(updateReplayPool(pool, fresh, 4, key(k)))
      for (const [slot, v] of next.entries()) expect(v === slot || (v >= 100 && v < 106)).toBe(true)
    }
  })

  it('a new sample enters a single-slot pool with probability one half', () => {
    let entered = 0
    const trials = 120
    for (let k = 0; k < trials; k++) {
      if (first(updateReplayPool(rows(1, 0), rows(1, 100), 1, key(k)))[0] === 100) entered++
    }
    expect(entered / trials).toBeGreaterThan(0.35)
    expect(entered / trials).toBeLessThan(0.65)
  })

  it('a later sample overwrites an earlier one that took the same slot', () => {
    // One slot and many fresh samples: whatever enters is the last of those that entered, so it is never the first one
    // unless it is the only one.
    const out = first(updateReplayPool(rows(1, 0), rows(8, 100), 1, key(3)))[0] as number
    expect(out === 0 || out >= 100).toBe(true)
    expect(out).not.toBe(100)
  })
})

describe('cycleGanAlgorithm with a pool', () => {
  it('keeps at most historySize samples of each domain and serialises them', () => {
    const alg = cycleGanAlgorithm(
      options({
        generatorAB: linearWith([
          [2, 0],
          [0, 2],
        ]),
        sampleA: (n, k) => normal(k, [n, 2]),
        sampleB: (n, k) => normal(k, [n, 2]),
        discriminatorA: mlp([2, 4, 1], { key: key(0) }),
        discriminatorB: mlp([2, 4, 1], { key: key(1) }),
        optimizers: { generator: adam({ learningRate: 0.01 }), discriminator: adam({ learningRate: 0.01 }) },
        historySize: 6,
        rounds: 3,
      }),
    )
    const first = runAlgorithm(alg, { maxSteps: 1, seed: 0 }).state
    expect(first.poolA?.shape).toEqual([4, 2])
    const { state } = runAlgorithm(alg, { maxSteps: 3, seed: 0 })
    expect(state.poolA?.shape).toEqual([6, 2])
    expect(state.poolB?.shape).toEqual([6, 2])
    const back = decodeState(alg, encodeState(alg, state) as never)
    expect(back?.poolB?.shape).toEqual([6, 2])
    expect(toArray(back?.poolA as Tensor)).toEqual(toArray(state.poolA as Tensor))
  })

  it('has no pool when historySize is 0', () => {
    const { state } = runAlgorithm(cycleGanAlgorithm(options()), { maxSteps: 1, seed: 0 })
    expect(state.poolA).toBeNull()
  })
})

describe('cycleGanAlgorithm trains', () => {
  it('lowers the cycle error of two linear generators', () => {
    const alg = cycleGanAlgorithm({
      generatorAB: new Linear(2, 2, { bias: false, key: key(0) }),
      generatorBA: new Linear(2, 2, { bias: false, key: key(1) }),
      discriminatorA: mlp([2, 6, 1], { key: key(2) }),
      discriminatorB: mlp([2, 6, 1], { key: key(3) }),
      sampleA: (n, k) => normal(k, [n, 2]),
      sampleB: (n, k) => normal(k, [n, 2]),
      optimizers: { generator: adam({ learningRate: 0.03 }), discriminator: adam({ learningRate: 0.01 }) },
      batchSize: 16,
      rounds: 60,
      cycleWeight: 10,
    })
    const rec = recorder()
    runAlgorithm(alg, { maxSteps: 60, seed: 1, tracer: rec })
    const { values } = metricSeries(rec.run(), 'cycle/errorA')
    expect(values.at(-1) as number).toBeLessThan(0.5 * (values[0] as number))
  })
})
