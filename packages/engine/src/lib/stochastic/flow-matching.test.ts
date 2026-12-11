import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { flowMatching, flowMatchingPath } from '../losses/index.ts'
import { adam } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { item, mean, mul, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import * as D from './index.ts'

const mean0 = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length

describe('flowMatchingBatch', () => {
  const x1 = tensor([
    [2, -1],
    [0.5, 3],
    [-2, 1],
  ])

  it('is the straight-path batch of the losses domain: x_t, and the target x1 - x0', () => {
    const batch = D.flowMatchingBatch(x1, key(3))
    const reference = flowMatchingPath(batch.x0, x1, batch.times)
    expect(toFlat(batch.xt)).toEqual(toFlat(reference.xt))
    expect(toFlat(batch.target)).toEqual(toFlat(reference.velocity))
    expect(batch.times.every((t) => t > 0 && t < 1)).toBe(true)
  })

  it('keeps the sigmaMin of the linear path: x_1 = data + sigmaMin noise', () => {
    const x0 = tensor([
      [1, 1],
      [1, 1],
      [1, 1],
    ])
    const batch = D.flowMatchingBatch(x1, key(3), { x0, sigmaMin: 0.25 })
    const reference = flowMatchingPath(x0, x1, batch.times, { sigmaMin: 0.25 })
    expect(toFlat(batch.xt)).toEqual(toFlat(reference.xt))
    expect(toFlat(batch.target)).toEqual(toFlat(reference.velocity))
  })

  it('moves a trigonometric pair along a quarter circle at speed pi / 2', () => {
    const batch = D.flowMatchingBatch([[0, 1]], key(0), { x0: [[1, 0]], path: 'trigonometric' })
    const [px = 0, py = 0] = toFlat(batch.xt)
    expect(px ** 2 + py ** 2).toBeCloseTo(1, 14)
    const [vx, vy] = toFlat(batch.target)
    expect(Math.hypot(vx ?? 0, vy ?? 0)).toBeCloseTo(Math.PI / 2, 14)
  })

  it('takes the pairs it is given, and fresh noise otherwise, reproducibly from the key', () => {
    const given = tensor([
      [9, 9],
      [8, 8],
      [7, 7],
    ])
    expect(toFlat(D.flowMatchingBatch(x1, key(1), { x0: given }).x0)).toEqual(toFlat(given))
    const [a, b] = [D.flowMatchingBatch(x1, key(1)), D.flowMatchingBatch(x1, key(1))]
    expect(toFlat(a.x0)).toEqual(toFlat(b.x0))
    expect(toFlat(D.flowMatchingBatch(x1, key(2)).x0)).not.toEqual(toFlat(a.x0))
  })

  it('draws logit-normal times that follow the density, and refuses a non-positive spread', () => {
    const high = D.flowTimes(key(0), 200, { logitNormal: [3, 0.2] })
    expect(Math.min(...high)).toBeGreaterThan(0.8)
    const centre = D.flowTimes(key(0), 400, { logitNormal: [0, 1] })
    expect(mean0(centre)).toBeCloseTo(0.5, 1)
    expect(Math.min(...centre)).toBeGreaterThan(0)
    expect(mean0(D.flowTimes(key(0), 400))).toBeCloseTo(0.5, 1)
    expect(() => D.flowTimes(key(0), 3, { logitNormal: [0, 0] })).toThrow(/sd must be positive/)
  })
})

describe('minibatchCoupling', () => {
  const permutations = (n: number): number[][] =>
    n === 0
      ? [[]]
      : permutations(n - 1).flatMap((p) => [...p, n - 1].map((_, i) => [...p.slice(0, i), n - 1, ...p.slice(i)]))
  const cost = (a: number[][], b: number[][], p: readonly number[]): number =>
    a.reduce((s, row, i) => s + row.reduce((u, v, d) => u + (v - (b[p[i] ?? 0]?.[d] ?? 0)) ** 2, 0), 0)

  it('pairs the nearest noise with each datum when that is the optimum', () => {
    expect(toArray(D.minibatchCoupling([[10], [0]], [[1], [9]]))).toEqual([[0], [10]])
  })

  it('finds the assignment of least total squared distance (against all 24 pairings of four points)', () => {
    const noise = toArray(normal(key(4), [4, 2])) as number[][]
    const data = toArray(normal(key(5), [4, 2])) as number[][]
    const best = Math.min(...permutations(4).map((p) => cost(noise, data, p)))
    const paired = toArray(D.minibatchCoupling(noise, data)) as number[][]
    const total = paired.reduce((s, row, i) => s + row.reduce((u, v, d) => u + (v - (data[i]?.[d] ?? 0)) ** 2, 0), 0)
    expect(total).toBeCloseTo(best, 12)
    // It is a reordering of the noise rows: the same rows, each once.
    expect([...paired].sort()).toEqual([...noise].sort())
  })

  it('lowers the mean squared path length of a batch, and the batch builder uses it on request', () => {
    const data = normal(key(8), [16, 2])
    const independent = D.flowMatchingBatch(data, key(9))
    const coupled = D.flowMatchingBatch(data, key(9), { coupling: 'minibatch-ot' })
    expect(toFlat(coupled.x0).slice().sort()).toEqual(toFlat(independent.x0).slice().sort())
    expect(item(mean(mul(coupled.target, coupled.target)))).toBeLessThan(
      item(mean(mul(independent.target, independent.target))),
    )
  })

  it('refuses batches of different sizes', () => {
    expect(() => D.minibatchCoupling([[0], [1]], [[0]])).toThrow(/noise rows/)
  })
})

describe('flowMatchingLoss', () => {
  const x1 = tensor([
    [2, -1],
    [0.5, 3],
    [-2, 1],
    [0, 0],
  ])

  it('is the flowMatching loss of the losses domain on the same batch, for any model', () => {
    const model: D.FlowModel = (xt, t) => mul(xt, 0.3 + (typeof t === 'number' ? t : 0))
    const batch = D.flowMatchingBatch(x1, key(6))
    const got = item(D.flowMatchingLoss(model, x1, key(6)))
    expect(got).toBeCloseTo(item(flowMatching(model(batch.xt, 0), batch.x0, x1)), 14)
    const withMin = item(D.flowMatchingLoss(model, x1, key(6), { sigmaMin: 0.1 }))
    const batchMin = D.flowMatchingBatch(x1, key(6), { sigmaMin: 0.1 })
    expect(withMin).toBeCloseTo(item(flowMatching(model(batchMin.xt, 0), batchMin.x0, x1, { sigmaMin: 0.1 })), 14)
  })

  it('is zero for a model that knows the velocity, and positive for one that does not', () => {
    const x0 = tensor([
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 0],
    ])
    expect(item(D.flowMatchingLoss(() => x1, x1, key(0), { x0 }))).toBeCloseTo(0, 30)
    expect(item(D.flowMatchingLoss((xt) => mul(xt, 0), x1, key(0), { x0 }))).toBeGreaterThan(1)
  })

  it('differentiates through the model: the gradient in a scale w is the mean of 2 (w x_t - u) x_t', () => {
    const batch = D.flowMatchingBatch(x1, key(7))
    const loss = (w: Value): Value => D.flowMatchingLoss((xt) => mul(xt, w), x1, key(7))
    const g = item(grad(loss)(tensor(0.7)))
    const [xt, u] = [toFlat(batch.xt), toFlat(batch.target)]
    const want = mean0(xt.map((x, i) => 2 * (0.7 * x - (u[i] ?? 0)) * x))
    expect(g).toBeCloseTo(want, 12)
  })
})

describe('training a velocity network', () => {
  const data = (): Value => mul(normal(key(11), [64, 1]), 0.1)

  it('lowers the loss from its first steps, with a time-dependent network, and logs it on the tape', () => {
    const network = D.scoreNetwork({ dim: 1, hidden: [16], key: key(2) })
    const seen: number[] = []
    const r = D.trainFlowMatching(network, data(), {
      steps: 60,
      rate: 0.01,
      batch: 32,
      key: key(3),
      onProgress: (step) => seen.push(step),
    })
    expect(r.losses).toHaveLength(60)
    expect(seen[0]).toBe(1)
    expect(seen.at(-1)).toBe(60)
    expect(mean0(r.losses.slice(-10))).toBeLessThan(0.6 * mean0(r.losses.slice(0, 5)))
    expect(r.losses.every(Number.isFinite)).toBe(true)
    expect(r.model(tensor([[0.2], [0.4]]), [0.3, 0.8]).shape).toEqual([2, 1])
  })

  it('is deterministic given the key', () => {
    const run = (): readonly number[] =>
      D.trainFlowMatching(D.scoreNetwork({ dim: 1, hidden: [4], key: key(2) }), data(), {
        steps: 5,
        batch: 8,
        key: key(3),
      }).losses
    expect(run()).toEqual(run())
  })

  it('runs as an Algorithm with the logged paths, from every path, coupling and time density', () => {
    const network = D.scoreNetwork({ dim: 2, hidden: [4], key: key(2) })
    const pairs = [normal(key(0), [16, 2]), mul(normal(key(1), [16, 2]), 0.3)] as const
    for (const options of [
      { path: 'trigonometric' as const },
      { path: D.linearSchedule() },
      { coupling: 'minibatch-ot' as const },
      { timeDensity: { logitNormal: [0, 1] as const } },
      { noise: pairs[0] },
    ]) {
      const alg = D.flowMatchingTrainer({
        data: pairs[1],
        network,
        optimizer: adam({ learningRate: 0.01 }),
        steps: 2,
        batchSize: 8,
        ...options,
      })
      const result = runAlgorithm(alg, { maxSteps: 2, key: key(1) })
      expect(result.state.step).toBe(2)
      expect(Number.isFinite(result.state.loss)).toBe(true)
      expect(alg.done?.(result.state, 2)).toBe('completed')
    }
    expect(Object.keys(D.flowTrainContract)).toEqual(['flow/loss', 'flow/gradNorm'])
  })

  it('refuses paired noise of a different length than the data', () => {
    expect(() =>
      D.flowMatchingTrainer({
        data: [[0], [1], [2]],
        noise: [[0], [1]],
        network: D.scoreNetwork({ dim: 1, hidden: [2] }),
        optimizer: adam({ learningRate: 0.1 }),
        steps: 1,
      }),
    ).toThrow(/noise rows/)
  })
})

describe('reflowPairs', () => {
  const noise = tensor([[1], [-0.5], [2]])
  const decay: D.FlowModel = (x) => mul(x, -1)

  it('carries each noise sample along a constant velocity by that velocity', () => {
    const { z0, z1 } = D.reflowPairs(() => tensor([[2], [2], [2]]), noise, { solver: 'euler', steps: 5 })
    expect(toFlat(z0)).toEqual(toFlat(noise))
    expect(toFlat(z1)).toEqual(toFlat(noise).map((v) => v + 2))
  })

  it('integrates dx/dt = -x to exp(-1) x, each solver closer than the one before it', () => {
    const error = (solver: D.FlowSolver): number =>
      Math.max(
        ...toFlat(D.reflowPairs(decay, noise, { solver, steps: 8 }).z1).map((v, i) =>
          Math.abs(v - (toFlat(noise)[i] ?? 0) * Math.exp(-1)),
        ),
      )
    const [e, m, h, r] = [error('euler'), error('midpoint'), error('heun'), error('rk4')]
    expect(e).toBeGreaterThan(m)
    expect(e).toBeGreaterThan(h)
    expect(Math.min(m, h)).toBeGreaterThan(r)
    expect(r).toBeLessThan(1e-4)
  })

  it('follows the exact flow of a Gaussian mixture to the data law: the pairs are monotone in one dimension', () => {
    const truth = D.gaussianMixtureTruth({ means: [[-1.5], [1.2]], stds: [0.25, 0.45], weights: [0.4, 0.6] })
    const z = tensor([[-1.5], [-0.5], [0], [0.5], [1.5]])
    const { z1 } = D.reflowPairs((x, t) => truth.velocity(x, t), z, { steps: 48 })
    const ends = toFlat(z1)
    expect(ends.every((v, i) => i === 0 || v > (ends[i - 1] ?? Number.POSITIVE_INFINITY))).toBe(true)
    const exact = toFlat(truth.flowMap(z, 0, 1, { steps: 48 })).map((d, i) => d + (toFlat(z)[i] ?? 0))
    for (const [i, v] of ends.entries()) expect(v).toBeCloseTo(exact[i] ?? Number.NaN, 10)
  })

  it('refuses fewer than one step', () => {
    expect(() => D.reflowPairs(decay, noise, { steps: 0 })).toThrow(/steps >= 1/)
  })
})

describe('networkFlow', () => {
  it('gives the network output at the time encoding of each row', () => {
    const network = D.scoreNetwork({ dim: 2, hidden: [4], key: key(5) })
    const flow = D.networkFlow(network, network.module.params)
    const x = tensor([
      [0.1, 0.2],
      [0.3, -0.4],
    ])
    const together = toArray(flow(x, [0.25, 0.75])) as number[][]
    const first = toArray(flow(tensor([[0.1, 0.2]]), 0.25)) as number[][]
    const second = toArray(flow(tensor([[0.3, -0.4]]), 0.75)) as number[][]
    expect(together[0]?.[0]).toBeCloseTo(first[0]?.[0] ?? Number.NaN, 12)
    expect(together[1]?.[1]).toBeCloseTo(second[0]?.[1] ?? Number.NaN, 12)
  })
})
