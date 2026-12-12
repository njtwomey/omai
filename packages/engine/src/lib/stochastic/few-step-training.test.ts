import { describe, expect, it } from 'vitest'
import { adam } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { concat, mul, reshape, tensor, toFlat, treeFlatten, type Value } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import * as D from './index.ts'

const flat = (v: Value): number[] => Array.from(toFlat(v))
const leaves = (params: unknown): number[] => treeFlatten(params as never).leaves.flatMap((leaf) => flat(leaf as Value))

/** Every number in a state of tensors, numbers, arrays and records. */
const numbers = (x: unknown): number[] => {
  if (typeof x === 'number') return [x]
  if (x === null || typeof x !== 'object') return []
  if ('shape' in x && 'dtype' in x) return flat(x as Value)
  return Object.values(x).flatMap(numbers)
}
const mean0 = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length

/** The exact denoiser of data N(0, s^2): D(x; sigma) = x s^2 / (s^2 + sigma^2). */
const gaussianDenoiser =
  (s: number): D.LevelDenoiser =>
  (x, sigma) => {
    const levels = typeof sigma === 'number' ? [sigma] : sigma
    return mul(x, reshape(tensor(levels.map((u) => (s * s) / (s * s + u * u))), [-1, 1]))
  }

describe('denoiserNetwork and networkDenoiser', () => {
  it('with the consistency parameterisation is the identity at the smallest level, whatever the weights', () => {
    const net = D.denoiserNetwork({ dim: 2, hidden: [4], parameterisation: 'consistency', key: key(3) })
    const x = tensor([
      [0.3, -1],
      [2, 0.5],
    ])
    expect(flat(D.networkDenoiser(net, net.module.params)(x, 0.002))).toEqual(flat(x))
  })

  it("with EDM's parameterisation is c_skip x + c_out F(c_in x, c_noise), with F the module on [c_in x, c_noise]", () => {
    const net = D.denoiserNetwork({ dim: 1, hidden: [4], key: key(3) })
    const c = D.edmPreconditioning(2, 0.5)
    const f = net.module.apply(net.module.params, tensor([[c.cIn * 1.5, c.cNoise]]), { train: false })
    expect(flat(D.networkDenoiser(net, net.module.params)(tensor([[1.5]]), 2))[0]).toBeCloseTo(
      c.cSkip * 1.5 + c.cOut * (flat(f)[0] ?? Number.NaN),
      14,
    )
  })

  it('takes a level per row', () => {
    const net = D.denoiserNetwork({ dim: 2, hidden: [4], key: key(3) })
    const f = D.networkDenoiser(net, net.module.params)
    const x = tensor([
      [0.3, -1],
      [2, 0.5],
    ])
    const together = flat(f(x, [0.5, 3]))
    expect(together.slice(0, 2)).toEqual(flat(f(tensor([[0.3, -1]]), 0.5)))
    expect(together.slice(2)).toEqual(flat(f(tensor([[2, 0.5]]), 3)))
    expect(concat([x, x], 0).shape).toEqual([4, 2])
  })
})

describe('consistencyTrainer', () => {
  const levels = [0.01, 0.05, 0.2, 0.6, 1.5, 4]
  const data = (): Value => normal(key(11), [64, 1])
  const trainer = (extra: Partial<D.ConsistencyTrainerOptions> = {}): ReturnType<typeof D.consistencyTrainer> =>
    D.consistencyTrainer({
      network: D.denoiserNetwork({ dim: 1, hidden: [8], parameterisation: 'consistency', key: key(2) }),
      data: data(),
      optimizer: adam({ learningRate: 0.01 }),
      steps: 2,
      batchSize: 16,
      levels,
      teacher: gaussianDenoiser(1),
      ...extra,
    })

  it('starts with the target at the student and moves it toward the student by the moving average', () => {
    const initial = leaves(trainer().init(key(1)).params)
    expect(leaves(trainer().init(key(1)).target)).toEqual(initial)
    for (const ema of [0, 0.5, 1]) {
      const alg = trainer({ ema })
      const state = runAlgorithm(alg, { maxSteps: 1, key: key(1) }).state
      const [params, target] = [leaves(state.params), leaves(state.target)]
      expect(params).not.toEqual(initial)
      for (const [i, v] of target.entries())
        expect(v).toBeCloseTo(ema * (initial[i] ?? 0) + (1 - ema) * (params[i] ?? 0), 14)
    }
  })

  it('moves the student toward the exact consistency function when the teacher is exact', () => {
    // f*(x, sigma) = x / sqrt(1 + sigma^2) for data N(0, 1): the end of the ODE trajectory through (x, sigma).
    const probe = tensor([[-2], [-1], [-0.3], [0.4], [1.2], [2.5]])
    const sigmas = [3, 1.5, 0.8, 0.4, 0.2, 0.1]
    const network = D.denoiserNetwork({ dim: 1, hidden: [16], parameterisation: 'consistency', key: key(2) })
    const distance = (params: Parameters<typeof D.networkDenoiser>[1]): number =>
      mean0(
        flat(D.networkDenoiser(network, params)(probe, sigmas)).map(
          (v, i) => (v - (flat(probe)[i] ?? 0) / Math.sqrt(1 + (sigmas[i] ?? 0) ** 2)) ** 2,
        ),
      )
    const alg = trainer({ network, optimizer: adam({ learningRate: 0.03 }), steps: 150, batchSize: 64, ema: 0.9 })
    const state = runAlgorithm(alg, { maxSteps: 150, key: key(1) }).state
    expect(distance(state.params)).toBeLessThan(0.05 * distance(network.module.params))
    expect(state.step).toBe(150)
    expect(Object.keys(D.consistencyTrainContract)).toEqual(['consistency/loss', 'consistency/gradNorm'])
  })

  it('runs as consistency training with no teacher, and is deterministic given the key', () => {
    const run = (): number[] =>
      leaves(runAlgorithm(trainer({ teacher: undefined as never }), { maxSteps: 3, key: key(5) }).state.params)
    const noTeacher = D.consistencyTrainer({
      network: D.denoiserNetwork({ dim: 1, hidden: [8], parameterisation: 'consistency', key: key(2) }),
      data: data(),
      optimizer: adam({ learningRate: 0.01 }),
      steps: 3,
      batchSize: 16,
      levels,
    })
    expect(noTeacher.config).toMatchObject({ mode: 'training' })
    expect(Number.isFinite(runAlgorithm(noTeacher, { maxSteps: 3, key: key(5) }).state.loss)).toBe(true)
    expect(trainer().config).toMatchObject({ mode: 'distillation' })
    expect(run()).toEqual(run())
  })
})

describe('progressive distillation', () => {
  const grid = [8, 4, 2, 1, 0]
  const make = (extra: Partial<D.ProgressiveOptions> = {}): D.ProgressiveOptions => ({
    teacher: gaussianDenoiser(1),
    network: D.denoiserNetwork({ dim: 1, hidden: [8], key: key(2) }),
    data: normal(key(11), [64, 1]),
    grid,
    rounds: 2,
    steps: 3,
    optimizer: adam({ learningRate: 0.01 }),
    batchSize: 16,
    ...extra,
  })

  it('halves the steps each round, hands the student on as the next teacher and restarts the optimiser', () => {
    const alg = D.progressiveDistillation(make())
    const seen: { round: number; teacher: number[]; params: number[]; optimiser: number[] }[] = []
    const result = runAlgorithm(
      {
        ...alg,
        step: (s, ctx) => {
          const n = alg.step(s, ctx)
          seen.push({
            round: n.round,
            teacher: leaves(n.teacher),
            params: leaves(n.params),
            optimiser: numbers(n.optState),
          })
          return n
        },
      },
      { maxSteps: 6, key: key(1) },
    )
    expect(seen.map((s) => s.round)).toEqual([0, 0, 1, 1, 1, 2])
    expect(result.state.round).toBe(2)
    expect(alg.done?.(result.state, 6)).toBe('completed')
    // At the end of round 0 the student becomes the teacher, with a fresh optimiser; round 1 trains on from it.
    expect(seen[2]?.teacher).toEqual(seen[2]?.params)
    expect(seen[2]?.optimiser.every((v) => v === 0)).toBe(true)
    expect(seen[3]?.teacher).toEqual(seen[2]?.teacher)
    expect(seen[3]?.params).not.toEqual(seen[3]?.teacher)
    expect(seen[3]?.optimiser.some((v) => v !== 0)).toBe(true)
  })

  it('keeps the student of every round with its grid', () => {
    const r = D.distilProgressive(gaussianDenoiser(1), D.denoiserNetwork({ dim: 1, hidden: [8], key: key(2) }), {
      data: normal(key(11), [64, 1]),
      grid,
      rounds: 2,
      steps: 3,
      batch: 16,
    })
    expect(r.rounds.map((round) => round.grid)).toEqual([
      [8, 2, 0],
      [8, 0],
    ])
    expect(r.losses).toHaveLength(6)
    expect(leaves(r.rounds[0]?.params)).not.toEqual(leaves(r.rounds[1]?.params))
  })

  it('learns a zero teacher: the target is 0 and the loss is the student output squared', () => {
    const r = D.distilProgressive((x) => mul(x, 0), D.denoiserNetwork({ dim: 1, hidden: [16], key: key(2) }), {
      data: normal(key(11), [64, 1]),
      grid: [4, 2, 1, 0.5, 0],
      rounds: 1,
      steps: 100,
      rate: 0.01,
      batch: 64,
    })
    expect(mean0(r.losses.slice(-10))).toBeLessThan(0.3 * mean0(r.losses.slice(0, 5)))
  })

  it('refuses a grid that does not fit the rounds', () => {
    for (const bad of [
      [4, 2, 1, 0],
      [8, 4, 2, 1],
      [8, 4, 4, 2, 0],
      [8, 4, 2, 1, 0.5],
    ])
      expect(() => D.progressiveDistillation(make({ grid: bad }))).toThrow(/grid must decrease/)
    expect(() => D.progressiveDistillation(make({ rounds: 0 }))).toThrow(/grid must decrease/)
  })
})

describe('fresh draws', () => {
  const sample = (k: ReturnType<typeof key>, n: number) => normal(k, [n, 1])
  const optimizer = adam({ learningRate: 0.01 })

  it('trains the consistency and progressive students from a sampler', () => {
    const consistency = D.consistencyTrainer({
      network: D.denoiserNetwork({ dim: 1, hidden: [4], parameterisation: 'consistency' }),
      sample,
      optimizer,
      steps: 3,
      batchSize: 8,
      levels: [0.1, 1, 10],
    })
    expect(runAlgorithm(consistency, { maxSteps: 3, key: key(1) }).state.step).toBe(3)
    const distilled = D.distilProgressive((x) => mul(x, 0), D.denoiserNetwork({ dim: 1, hidden: [4] }), {
      sample,
      grid: [2, 1, 0],
      rounds: 1,
      steps: 2,
      batch: 8,
    })
    expect(distilled.losses).toHaveLength(2)
  })

  it('asks for exactly one source of data, of the right shape', () => {
    const base = { network: D.denoiserNetwork({ dim: 1, hidden: [4] }), optimizer, steps: 1, levels: [0.1, 1] }
    expect(() => D.consistencyTrainer(base)).toThrow(/either data or sample/)
    expect(() => D.consistencyTrainer({ ...base, data: [[0]], sample })).toThrow(/either data or sample/)
    const short = D.consistencyTrainer({ ...base, batchSize: 8, sample: (k) => normal(k, [2, 1]) })
    expect(() => runAlgorithm(short, { maxSteps: 1, key: key(1) })).toThrow(/sample must give/)
  })
})
