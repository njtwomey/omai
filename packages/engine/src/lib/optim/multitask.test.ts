import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { foldIn, key, permutation } from '../random/index.ts'
import { item, tensor, toFlat, type Value } from '../tensor/index.ts'
import { applyUpdates, chain, sgd } from './index.ts'
import {
  cagrad,
  combineGradients,
  gradNormWeights,
  mgdaDirection,
  multiTaskGradient,
  pcGrad,
  uncertaintyWeights,
} from './multitask.ts'

type Vec = readonly number[]
const dot = (a: Vec, b: Vec): number => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)
const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: Vec, expected: Vec, digits = 12): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}

describe('pcGrad', () => {
  it('projects two conflicting gradients off each other, from the original gradients', () => {
    // g1 = (1, 1), g2 = (-1, 0), g1.g2 = -1: g1 -> g1 + g2 = (0, 1); g2 -> g2 + g1 / 2 = (-0.5, 0.5).
    const d = flat(
      pcGrad([
        [1, 1],
        [-1, 0],
      ]),
    )
    expect(d[0]).toBeCloseTo(-0.5, 14)
    expect(d[1]).toBeCloseTo(1.5, 14)
  })

  it('is the plain sum when no two gradients conflict', () => {
    expect(
      flat(
        pcGrad([
          [1, 2],
          [3, 0.5],
          [0.1, 4],
        ]),
      ),
    ).toEqual([4.1, 6.5])
  })

  it('matches a plain-array port of the algorithm on four random gradients, in the given order and a keyed one', () => {
    const g = [
      [1, -2, 0.5],
      [-1, 0.3, 2],
      [0.4, 1.5, -1],
      [-0.7, -0.2, -0.9],
    ]
    const port = (order: (i: number) => number[]): number[] => {
      const total = [0, 0, 0]
      g.forEach((own, i) => {
        const gi = [...own]
        for (const j of order(i)) {
          const inner = dot(gi, g[j] as Vec)
          if (inner < 0) {
            const n = dot(g[j] as Vec, g[j] as Vec)
            for (let c = 0; c < 3; c++) gi[c] = (gi[c] ?? 0) - (inner / n) * (g[j]?.[c] ?? 0)
          }
        }
        for (let c = 0; c < 3; c++) total[c] = (total[c] ?? 0) + (gi[c] ?? 0)
      })
      return total
    }
    const natural = (i: number): number[] => [0, 1, 2, 3].filter((j) => j !== i)
    close(flat(pcGrad(g)), port(natural))
    const k = key(5)
    const keyed = (i: number): number[] => Array.from(permutation(foldIn(k, i), 3).data, (p) => natural(i)[p] as number)
    close(flat(pcGrad(g, { key: k })), port(keyed))
    expect(flat(pcGrad(g, { key: k }))).toEqual(flat(pcGrad(g, { key: k })))
  })

  it('works on parameter trees and returns the structure it was given', () => {
    const a = { w: tensor([[1, 1]]), b: tensor([0]) }
    const b = { w: tensor([[-1, 0]]), b: tensor([0]) }
    const d = pcGrad([a, b]) as typeof a
    expect(flat(d.w)).toEqual(flat(tensor([-0.5, 1.5])))
    expect(d.w.shape).toEqual([1, 2])
    expect(flat(d.b)).toEqual([0])
  })

  it('rejects an empty list and gradients of different sizes', () => {
    expect(() => pcGrad([])).toThrow(/at least one/)
    expect(() => pcGrad([[1, 2], [1]])).toThrow(/same number/)
  })
})

describe('mgdaDirection', () => {
  it('finds the min-norm point of two orthogonal gradients: weights 1/5 and 4/5', () => {
    const r = mgdaDirection([
      [2, 0],
      [0, 1],
    ])
    expect(flat(r.weights)[0]).toBeCloseTo(0.2, 8)
    expect(flat(r.weights)[1]).toBeCloseTo(0.8, 8)
    expect(flat(r.direction)[0]).toBeCloseTo(0.4, 8)
    expect(flat(r.direction)[1]).toBeCloseTo(0.8, 8)
  })

  it('agrees with the closed form of two tasks, lambda = clip((g2 - g1).g2 / |g1 - g2|^2) on five pairs', () => {
    const pairs: [Vec, Vec][] = [
      [
        [1, 2, 0],
        [0.5, -1, 2],
      ],
      [
        [3, 0, 1],
        [-1, 2, 0.5],
      ],
      [
        [1, 1, 1],
        [2, 2, 2.5],
      ],
      [
        [-2, 1, 0],
        [1, 1, 1],
      ],
      [
        [0.1, 0.2, 0.3],
        [-0.3, 0.1, 0.5],
      ],
    ]
    for (const [a, b] of pairs) {
      const diff = a.map((v, i) => v - (b[i] ?? 0))
      const lambda = Math.min(
        1,
        Math.max(
          0,
          dot(
            diff.map((v) => -v),
            b,
          ) / dot(diff, diff),
        ),
      )
      const r = mgdaDirection([a, b])
      expect(flat(r.weights)[0]).toBeCloseTo(lambda, 7)
      close(
        flat(r.direction),
        a.map((v, i) => lambda * v + (1 - lambda) * (b[i] ?? 0)),
        7,
      )
    }
  })

  it('satisfies the optimality conditions on three gradients: d.g_t >= |d|^2, with equality on the support', () => {
    const g = [
      [1, 0.2, -0.5, 1],
      [-0.4, 1, 0.3, 0.2],
      [0.2, -0.3, 1, -0.6],
    ]
    const r = mgdaDirection(g)
    const d = flat(r.direction)
    const w = flat(r.weights)
    expect(w.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10)
    g.forEach((gt, t) => {
      expect(dot(gt, d)).toBeGreaterThanOrEqual(dot(d, d) - 1e-7)
      if ((w[t] ?? 0) > 1e-6) expect(dot(gt, d)).toBeCloseTo(dot(d, d), 6)
    })
  })

  it('returns zero when the origin is in the hull, and the gradient itself when they are all equal', () => {
    expect(
      flat(
        mgdaDirection([
          [1, 0],
          [-1, 0],
        ]).direction,
      ).map(Math.abs),
    ).toEqual([0, 0])
    const same = mgdaDirection([
      [1, 2],
      [1, 2],
      [1, 2],
    ])
    expect(flat(same.direction)[0]).toBeCloseTo(1, 7)
    expect(flat(same.direction)[1]).toBeCloseTo(2, 7)
    expect(flat(mgdaDirection([[3, 4]]).weights)).toEqual([1])
  })
})

describe('cagrad', () => {
  const g = [
    [2, 0.5],
    [-1, 1],
    [0.3, -1.5],
  ]
  const mean = [0, 1].map((c) => g.reduce((s, v) => s + (v[c] ?? 0), 0) / 3)

  it('is the average gradient at c = 0', () => {
    close(flat(cagrad(g, { c: 0 }).direction), mean)
  })

  it('has a dual optimum: min_t g_t.d equals the dual objective at its weights and no simplex point does better', () => {
    const c = 0.8
    const r = cagrad(g, { c, rescale: 'none' })
    const d = flat(r.direction)
    const radius = c * Math.sqrt(dot(mean, mean))
    const dual = (w: Vec): number => {
      const gw = [0, 1].map((k) => g.reduce((s, v, t) => s + (w[t] ?? 0) * (v[k] ?? 0), 0))
      return dot(gw, mean) + radius * Math.sqrt(dot(gw, gw))
    }
    const worst = Math.min(...g.map((gt) => dot(gt, d)))
    expect(worst).toBeCloseTo(dual(flat(r.weights)), 7)
    for (let i = 0; i <= 40; i++) {
      for (let j = 0; i + j <= 40; j++)
        expect(dual([i / 40, j / 40, 1 - (i + j) / 40])).toBeGreaterThanOrEqual(worst - 1e-9)
    }
    // The direction stays on the sphere of radius c |g0| around the mean and improves the worst task over the mean.
    expect(Math.hypot((d[0] ?? 0) - (mean[0] ?? 0), (d[1] ?? 0) - (mean[1] ?? 0))).toBeCloseTo(radius, 7)
    expect(worst).toBeGreaterThan(Math.min(...g.map((gt) => dot(gt, mean))))
  })

  it('scales its direction by 1 + c^2 by default, 1 + c or not at all', () => {
    const c = 0.6
    const raw = flat(cagrad(g, { c, rescale: 'none' }).direction)
    close(
      flat(cagrad(g, { c }).direction),
      raw.map((v) => v / (1 + c * c)),
    )
    close(
      flat(cagrad(g, { c, rescale: 'one-plus-c' }).direction),
      raw.map((v) => v / (1 + c)),
    )
  })

  it('approaches the MGDA direction as c grows', () => {
    // Gradients that all point upwards, so the origin is outside their hull and the MGDA direction is not zero.
    const up = [
      [2, 0.5],
      [0.5, 1],
      [-0.2, 1.5],
    ]
    const d = flat(cagrad(up, { c: 200, rescale: 'none' }).direction)
    const m = flat(mgdaDirection(up).direction)
    const cosine = dot(d, m) / Math.sqrt(dot(d, d) * dot(m, m))
    expect(cosine).toBeGreaterThan(0.9999)
  })

  it('rejects a negative c', () => {
    expect(() => cagrad(g, { c: -1 })).toThrow(/non-negative/)
  })
})

describe('combineGradients and multiTaskGradient', () => {
  const g = [
    [1, 1],
    [-1, 0],
  ]

  it('sums, averages with weights, and names the rule', () => {
    expect(flat(combineGradients(g, { rule: 'sum' }).direction)).toEqual([0, 1])
    expect(flat(combineGradients(g, { rule: 'mean' }).direction)).toEqual([0, 0.5])
    expect(flat(combineGradients(g, { rule: 'mean', weights: [3, 1] }).direction)).toEqual([0.5, 0.75])
    expect(() => combineGradients(g, { rule: 'sum', weights: [1, 2, 3] })).toThrow(/one weight per task/)
    expect(flat(combineGradients(g, { rule: 'pcgrad' }).direction)).toEqual(flat(pcGrad(g)))
  })

  it('is a gradient transformation over a list of task gradients, in a chain ahead of an optimiser', () => {
    const t = chain(multiTaskGradient({ rule: 'pcgrad' }), sgd({ learningRate: 0.5 }))
    const params = tensor([1, 1])
    const u = t.update([tensor([1, 1]), tensor([-1, 0])], t.init(params), params)
    expect(flat(applyUpdates(params, u.updates))).toEqual([1 + 0.25, 1 - 0.75])
    expect(() => multiTaskGradient().update(tensor([1, 2]), { step: 0 })).toThrow(/array/)
  })
})

describe('uncertaintyWeights', () => {
  it('weights regression losses by exp(-s) / 2 and adds s / 2', () => {
    const r = uncertaintyWeights([4, 1], [Math.log(4), 0])
    expect(item(r.total)).toBeCloseTo(0.5 + Math.log(4) / 2 + 0.5, 12)
    expect(flat(r.weights)[0]).toBeCloseTo(0.125, 12)
  })

  it('has its optimum at s = log L for regression and log 2L for classification', () => {
    const f =
      (kind: 'regression' | 'classification') =>
      (s: Value): Value =>
        uncertaintyWeights([3], s, { kind }).total
    const sOf = (x: number): Value => tensor([x])
    expect(Math.abs(flat(grad(f('regression'))(sOf(Math.log(3))))[0] as number)).toBeLessThan(1e-12)
    expect(Math.abs(flat(grad(f('classification'))(sOf(Math.log(6))))[0] as number)).toBeLessThan(1e-12)
    expect(item(uncertaintyWeights([3], [0], { kind: 'classification' }).total)).toBeCloseTo(3, 12)
    expect(item(uncertaintyWeights([3, 3], [0, 0], { kind: ['regression', 'classification'] }).total)).toBeCloseTo(
      4.5,
      12,
    )
  })

  it('is differentiable in the losses (the gradient is the effective weight)', () => {
    const g = grad((l: Value) => uncertaintyWeights([l, l], [0.5, -0.5]).total)(tensor(2))
    expect(item(g as Value)).toBeCloseTo(0.5 * (Math.exp(-0.5) + Math.exp(0.5)), 12)
    expect(() => uncertaintyWeights([1, 2], [0])).toThrow(/one log-variance/)
  })
})

describe('gradNormWeights', () => {
  it('lowers the weight of the task whose gradient is large, keeps the sum at the number of tasks', () => {
    const r = gradNormWeights({ weights: [1, 1], gradNorms: [10, 1], losses: [1, 1], initialLosses: [1, 1] })
    // Steps of rate n_t sign(G_t - target_t): 1 - 0.025 * 10 = 0.75 and 1 + 0.025 * 1 = 1.025, rescaled to sum to 2.
    expect(flat(r.weights)[0]).toBeCloseTo((2 * 0.75) / 1.775, 12)
    expect(flat(r.weights)[1]).toBeCloseTo((2 * 1.025) / 1.775, 12)
    expect(flat(r.targets)[0]).toBeCloseTo(5.5, 12)
    expect(r.loss).toBeCloseTo(9, 12)
  })

  it('raises the target of the task that trains more slowly (alpha > 0)', () => {
    const r = gradNormWeights(
      { weights: [1, 1], gradNorms: [1, 1], losses: [0.5, 1], initialLosses: [1, 1] },
      { alpha: 1 },
    )
    // rel = (0.5, 1), mean 0.75: targets = 1 * (0.667, 1.333).
    expect(flat(r.targets)[0]).toBeCloseTo(2 / 3, 12)
    expect(flat(r.targets)[1]).toBeCloseTo(4 / 3, 12)
  })

  it('with alpha = 0 repeated updates make the weighted gradient norms equal (weights proportional to 1 / norm)', () => {
    let weights: Value = tensor([1, 1])
    for (let i = 0; i < 4000; i++) {
      weights = gradNormWeights(
        { weights, gradNorms: [10, 1], losses: [1, 1], initialLosses: [1, 1] },
        { alpha: 0, rate: 0.002 },
      ).weights
    }
    const w = flat(weights)
    expect(w[0]).toBeCloseTo(2 / 11, 1)
    expect(w[1]).toBeCloseTo(20 / 11, 1)
    expect((w[0] as number) + (w[1] as number)).toBeCloseTo(2, 10)
  })

  it('rejects vectors of different lengths', () => {
    expect(() => gradNormWeights({ weights: [1, 1], gradNorms: [1], losses: [1, 1], initialLosses: [1, 1] })).toThrow(
      /length/,
    )
  })
})
