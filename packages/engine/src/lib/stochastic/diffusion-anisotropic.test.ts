import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { key } from '../random/index.ts'
import { sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import * as D from './index.ts'

// A fixed noise level, so that alpha and sigma are the plain numbers of the closed forms below.
const [ALPHA, SIGMA] = [0.6, 0.8]
const fixed = D.defineSchedule({
  name: 'fixed',
  kind: 'vp',
  tMin: 0.5,
  tMax: 0.5,
  alpha: () => ALPHA,
  sigma: () => SIGMA,
})
const clean = D.defineSchedule({ name: 'clean', kind: 'vp', tMin: 0, tMax: 0, alpha: () => 1, sigma: () => 0 })

type Matrix = readonly [readonly [number, number], readonly [number, number]]
const inverse = (m: Matrix): Matrix => {
  const det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
  return [
    [m[1][1] / det, -m[0][1] / det],
    [-m[1][0] / det, m[0][0] / det],
  ]
}
const times = (m: Matrix, v: readonly [number, number]): [number, number] => [
  m[0][0] * v[0] + m[0][1] * v[1],
  m[1][0] * v[0] + m[1][1] * v[1],
]
const product = (a: Matrix, b: Matrix): Matrix => [
  [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
  [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
]
const transpose2 = (m: Matrix): Matrix => [
  [m[0][0], m[1][0]],
  [m[0][1], m[1][1]],
]
const rotation = (a: number): Matrix => [
  [Math.cos(a), -Math.sin(a)],
  [Math.sin(a), Math.cos(a)],
]
const rows = (v: Value): number[][] => toArray(v) as number[][]

/** The log density of N(mean, cov) at x. */
function logNormal(x: readonly [number, number], mean: readonly [number, number], cov: Matrix): number {
  const d: [number, number] = [x[0] - mean[0], x[1] - mean[1]]
  const q = times(inverse(cov), d)
  const det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0]
  return -0.5 * (d[0] * q[0] + d[1] * q[1]) - 0.5 * Math.log(det) - Math.log(2 * Math.PI)
}

const axes = [
  [1, 0.4],
  [0.3, 0.9],
]
const centres = [
  [-1, 0.5],
  [1.5, -1],
]
const axisAligned = D.gaussianMixtureTruth({ means: centres, stds: axes, weights: [1, 3] })
const points = [
  [0.4, -0.7],
  [-1.2, 1.1],
  [2, 0.3],
]

describe('gaussianMixtureTruth with a spread per axis', () => {
  it('has the log density of the noised mixture, a product of one normal per axis in each component', () => {
    const got = toFlat(axisAligned.logDensity(points, fixed, 0.5))
    points.forEach((p, i) => {
      const terms = [0.25, 0.75].map((w, k) => {
        const s = axes[k] as number[]
        const cov: Matrix = [
          [ALPHA ** 2 * (s[0] as number) ** 2 + SIGMA ** 2, 0],
          [0, ALPHA ** 2 * (s[1] as number) ** 2 + SIGMA ** 2],
        ]
        const c = centres[k] as number[]
        return (
          w *
          Math.exp(
            logNormal([p[0] as number, p[1] as number], [ALPHA * (c[0] as number), ALPHA * (c[1] as number)], cov),
          )
        )
      })
      expect(got[i]).toBeCloseTo(Math.log(terms.reduce((a, b) => a + b, 0)), 12)
    })
  })

  it('has a score that is the gradient of the log density, a posterior mean by Tweedie and a one-component score', () => {
    const score = rows(axisAligned.score(points, fixed, 0.5))
    const viaGrad = rows(grad((x: Value) => sum(axisAligned.logDensity(x, fixed, 0.5)))(tensor(points)) as Value)
    const mean = rows(axisAligned.posteriorMean(points, fixed, 0.5))
    points.forEach((p, i) => {
      for (const c of [0, 1]) {
        expect(score[i]?.[c]).toBeCloseTo(viaGrad[i]?.[c] ?? Number.NaN, 10)
        expect(mean[i]?.[c]).toBeCloseTo(((p[c] as number) + SIGMA ** 2 * (score[i]?.[c] as number)) / ALPHA, 10)
      }
    })
    // With one component the mixture score is the component's.
    const single = D.gaussianMixtureTruth({ means: [centres[0] as number[]], stds: [axes[0] as number[]] })
    expect(rows(single.score(points, fixed, 0.5))).toEqual(rows(single.componentScore(0, points, fixed, 0.5)))
  })

  it('keeps a round mixture unchanged: one spread for all is the same as that spread on every axis', () => {
    const round = D.gaussianMixtureTruth({ means: centres, stds: 0.4 })
    const each = D.gaussianMixtureTruth({
      means: centres,
      stds: [
        [0.4, 0.4],
        [0.4, 0.4],
      ],
    })
    expect(rows(round.score(points, fixed, 0.5))).toEqual(rows(each.score(points, fixed, 0.5)))
    expect(rows(round.velocity(points, 0.3))).toEqual(rows(each.velocity(points, 0.3)))
  })
})

describe('gaussianMixtureTruth with full covariances', () => {
  const sigma: Matrix = [
    [2, 0.8],
    [0.8, 1],
  ]
  const centre: [number, number] = [0.5, -0.5]
  const tilted = D.gaussianMixtureTruth({ means: [centre], covariances: [sigma] })

  it('is one Gaussian with covariance alpha^2 Sigma + sigma^2 I: density, score, posterior mean and covariance', () => {
    const v: Matrix = [
      [ALPHA ** 2 * sigma[0][0] + SIGMA ** 2, ALPHA ** 2 * sigma[0][1]],
      [ALPHA ** 2 * sigma[1][0], ALPHA ** 2 * sigma[1][1] + SIGMA ** 2],
    ]
    const density = toFlat(tilted.logDensity(points, fixed, 0.5))
    const score = rows(tilted.score(points, fixed, 0.5))
    const mean = rows(tilted.posteriorMean(points, fixed, 0.5))
    const covariance = toArray(tilted.posteriorCovariance(points, fixed, 0.5)) as number[][][]
    const vInverse = inverse(v)
    const shrink = product(sigma, vInverse)
    points.forEach((p, i) => {
      const x: [number, number] = [p[0] as number, p[1] as number]
      expect(density[i]).toBeCloseTo(logNormal(x, [ALPHA * centre[0], ALPHA * centre[1]], v), 11)
      const offset: [number, number] = [x[0] - ALPHA * centre[0], x[1] - ALPHA * centre[1]]
      const want = times(vInverse, offset)
      expect(score[i]?.[0]).toBeCloseTo(-want[0], 11)
      expect(score[i]?.[1]).toBeCloseTo(-want[1], 11)
      const pull = times(shrink, offset)
      expect(mean[i]?.[0]).toBeCloseTo(centre[0] + ALPHA * pull[0], 11)
      expect(mean[i]?.[1]).toBeCloseTo(centre[1] + ALPHA * pull[1], 11)
    })
    // Cov[x_0 | x_t] = sigma^2 Sigma V^-1 whatever x_t is.
    const posterior = product(sigma, vInverse)
    for (const c of covariance) {
      expect(c[0]?.[0]).toBeCloseTo(SIGMA ** 2 * posterior[0][0], 11)
      expect(c[0]?.[1]).toBeCloseTo(SIGMA ** 2 * posterior[0][1], 11)
      expect(c[1]?.[0]).toBeCloseTo(SIGMA ** 2 * posterior[1][0], 11)
      expect(c[1]?.[1]).toBeCloseTo(SIGMA ** 2 * posterior[1][1], 11)
    }
  })

  it('is equivariant: rotating the means and covariances rotates the density, score, denoiser, velocity and model', () => {
    const turn = rotation(0.7)
    const base = D.gaussianMixtureTruth({ means: centres, stds: axes, weights: [1, 3] })
    const covariances = axes.map((s) => {
      const d: Matrix = [
        [(s[0] as number) ** 2, 0],
        [0, (s[1] as number) ** 2],
      ]
      return product(product(turn, d), transpose2(turn))
    })
    const turned = D.gaussianMixtureTruth({
      means: centres.map((c) => times(turn, [c[0] as number, c[1] as number])),
      covariances,
      weights: [1, 3],
    })
    const rotate = (r: number[][]): number[][] => r.map((v) => times(turn, [v[0] as number, v[1] as number]))
    const moved = rotate(points)
    const [lt, lb] = [toFlat(turned.logDensity(moved, fixed, 0.5)), toFlat(base.logDensity(points, fixed, 0.5))]
    lt.forEach((v, i) => {
      expect(v).toBeCloseTo(lb[i] ?? Number.NaN, 11)
    })
    const same = (a: number[][], b: number[][]): void => {
      a.forEach((row, i) => {
        row.forEach((v, c) => {
          expect(v).toBeCloseTo(b[i]?.[c] ?? Number.NaN, 10)
        })
      })
    }
    same(rows(turned.score(moved, fixed, 0.5)), rotate(rows(base.score(points, fixed, 0.5))))
    same(rows(turned.posteriorMean(moved, fixed, 0.5)), rotate(rows(base.posteriorMean(points, fixed, 0.5))))
    same(rows(turned.componentScore(1, moved, fixed, 0.5)), rotate(rows(base.componentScore(1, points, fixed, 0.5))))
    same(rows(turned.velocity(moved, 0.3)), rotate(rows(base.velocity(points, 0.3))))
    same(rows(turned.velocity(moved, 0.8, 'trigonometric')), rotate(rows(base.velocity(points, 0.8, 'trigonometric'))))
    same(
      rows(turned.model(fixed, 'epsilon')(tensor(moved), 0.5) as Value),
      rotate(rows(base.model(fixed, 'epsilon')(tensor(points), 0.5) as Value)),
    )
    // The posterior covariance turns as R C R^T.
    const [c0, c1] = [
      (toArray(base.posteriorCovariance(points, fixed, 0.5)) as number[][][])[1] as number[][],
      (toArray(turned.posteriorCovariance(moved, fixed, 0.5)) as number[][][])[1] as number[][],
    ]
    const want = product(
      product(turn, [
        [c0[0]?.[0] as number, c0[0]?.[1] as number],
        [c0[1]?.[0] as number, c0[1]?.[1] as number],
      ]),
      transpose2(turn),
    )
    for (const [i, c] of [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ] as const)
      expect(c1[i]?.[c]).toBeCloseTo(want[i][c], 10)
  })

  it('draws points with the covariance it was given and the component frequencies of the weights', () => {
    const { x, component } = tilted.sample(key(3), 20000)
    const r = rows(x)
    const n = r.length
    const m = [0, 1].map((c) => r.reduce((a, row) => a + (row[c] as number), 0) / n)
    const cov = (a: number, b: number): number =>
      r.reduce(
        (acc, row) => acc + ((row[a] as number) - (m[a] as number)) * ((row[b] as number) - (m[b] as number)),
        0,
      ) / n
    expect(m[0]).toBeCloseTo(centre[0], 1)
    expect(m[1]).toBeCloseTo(centre[1], 1)
    expect(cov(0, 0)).toBeCloseTo(2, 1)
    expect(cov(0, 1)).toBeCloseTo(0.8, 1)
    expect(cov(1, 1)).toBeCloseTo(1, 1)
    expect(component.every((c) => c === 0)).toBe(true)
  })
})

describe('conditioning a mixture with spread per axis or tilted components', () => {
  const tiltedTwo = D.gaussianMixtureTruth({
    means: [
      [-1, 0.5],
      [1.5, -1],
    ],
    covariances: [
      [
        [1, 0.6],
        [0.6, 0.8],
      ],
      [
        [0.5, -0.2],
        [-0.2, 1.5],
      ],
    ],
    weights: [1, 2],
  })

  it('gives the Gaussian conditional of each tilted component, weighted by how well it explains the known coordinate', () => {
    const given = 0.4
    const law = tiltedTwo.conditional({ mask: [1, 0], values: [given, 0] })
    expect(law.dim).toBe(1)
    const comps = [
      {
        w: 1 / 3,
        mu: [-1, 0.5],
        s: [
          [1, 0.6],
          [0.6, 0.8],
        ],
      },
      {
        w: 2 / 3,
        mu: [1.5, -1],
        s: [
          [0.5, -0.2],
          [-0.2, 1.5],
        ],
      },
    ]
    const explained = comps.map(
      (c) =>
        (c.w * Math.exp((-0.5 * (given - (c.mu[0] as number)) ** 2) / (c.s[0]?.[0] as number))) /
        Math.sqrt(c.s[0]?.[0] as number),
    )
    const total = explained.reduce((a, b) => a + b, 0)
    const density = (y: number): number =>
      comps.reduce((acc, c, k) => {
        const s00 = c.s[0]?.[0] as number
        const s01 = c.s[0]?.[1] as number
        const s11 = c.s[1]?.[1] as number
        const mean = (c.mu[1] as number) + (s01 / s00) * (given - (c.mu[0] as number))
        const variance = s11 - (s01 * s01) / s00
        return (
          acc +
          (((explained[k] as number) / total) * Math.exp((-0.5 * (y - mean) ** 2) / variance)) /
            Math.sqrt(2 * Math.PI * variance)
        )
      }, 0)
    const ys = [[-1], [0], [0.7], [2]]
    const got = toFlat(law.logDensity(ys, clean, 0))
    ys.forEach((y, i) => {
      expect(got[i]).toBeCloseTo(Math.log(density(y[0] as number)), 10)
    })
  })

  it('conditions an axis-aligned mixture by the known axis alone, and a tilted one to the same law with a diagonal covariance', () => {
    const spread = [
      [0.7, 0.3],
      [0.5, 1.1],
    ]
    const means = [
      [-1, 0.5],
      [1.5, -1],
    ]
    const byAxis = D.gaussianMixtureTruth({ means, stds: spread })
    const diagonal = D.gaussianMixtureTruth({
      means,
      covariances: spread.map((s) => [
        [(s[0] as number) ** 2, 0],
        [0, (s[1] as number) ** 2],
      ]),
    })
    const [a, b] = [
      byAxis.conditional({ mask: [0, 1], values: [0, 0.2] }),
      diagonal.conditional({ mask: [0, 1], values: [0, 0.2] }),
    ]
    const ys = [[-1.4], [0.1], [1.9]]
    const [la, lb] = [toFlat(a.logDensity(ys, clean, 0)), toFlat(b.logDensity(ys, clean, 0))]
    la.forEach((v, i) => {
      expect(v).toBeCloseTo(lb[i] ?? Number.NaN, 10)
    })
  })
})

describe('gaussianMixtureTruth refusals', () => {
  it('refuses spreads given twice, covariances that are not positive definite and shapes that do not fit', () => {
    const means = [
      [0, 0],
      [1, 1],
    ]
    const identity = [
      [1, 0],
      [0, 1],
    ]
    expect(() => D.gaussianMixtureTruth({ means, stds: 1, covariances: [identity, identity] })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
    expect(() =>
      D.gaussianMixtureTruth({
        means,
        covariances: [
          [
            [1, 2],
            [2, 1],
          ],
          identity,
        ],
      }),
    ).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => D.gaussianMixtureTruth({ means, covariances: [identity] })).toThrow(
      expect.objectContaining({ code: 'shape' }),
    )
    expect(() => D.gaussianMixtureTruth({ means, stds: [[1, 1, 1]] })).toThrow(
      expect.objectContaining({ code: 'shape' }),
    )
    expect(() => D.gaussianMixtureTruth({ means, stds: [[1, 0]] })).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => D.gaussianMixtureTruth({ means, weights: [1] })).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => D.gaussianMixtureTruth({ means: [] })).toThrow(expect.objectContaining({ code: 'value' }))
  })
})
