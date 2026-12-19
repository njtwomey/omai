import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { nonstationaryMixture } from '../datasets/index.ts'
import { meanCorrelationCoefficient } from '../metrics/index.ts'
import { qr } from '../numerics/linalg/index.ts'
import { key, laplace, normal } from '../random/index.ts'
import {
  abs,
  add,
  arange,
  cos,
  matmul,
  maximum,
  mul,
  primalOf,
  sin,
  stack,
  type Tensor,
  tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { fastIca } from './ica.ts'
import {
  contrastiveIcaAlgorithm,
  generalisedContrastiveLearning,
  permutationContrastiveLearning,
  timeContrastiveLearning,
} from './nonlinear-ica.ts'

const n = 2048

/** The sources through two rotations with a leaky rectifier between them. */
function mix(s: Tensor): Tensor {
  let h = s
  for (let l = 0; l < 2; l++) {
    if (l > 0) h = maximum(h, mul(h, 0.2)) as Tensor
    h = matmul(h, primalOf(qr(normal(key(7 + l), [2, 2])).q) as Tensor) as Tensor
  }
  return h
}

const linear = (x: Tensor, truth: Tensor): number =>
  meanCorrelationCoefficient(fastIca().fit({ x }).transform(x), truth).value

describe('nonlinear ICA by contrastive learning', () => {
  const { data, truth } = generate(nonstationaryMixture, { knobs: { n, segments: 16 } })
  const x = data.x as Tensor
  const sizes = abs(truth.latents?.['sources'] as Tensor) as Tensor

  it('recovers the sizes of nonstationary sources by time-contrastive learning, where linear ICA cannot', () => {
    // The linear ICA at the end can settle on a poorer unmixing for an unlucky key (0.915 for key 4, 0.965 to 0.992 for
    // keys 0 to 7 otherwise, and 0.75 once measured), so the score is the mean over eight keys (0.971 measured).
    const scores = Array.from(toFlat(arange(8))).map((k) => {
      const fitted = timeContrastiveLearning({ steps: 600 }).fit({ x, y: data.y as Tensor }, { key: key(k) })
      return meanCorrelationCoefficient(fitted.transform(x), sizes).value
    })
    expect(scores.reduce((a, v) => a + v, 0) / scores.length).toBeGreaterThan(0.95)
    expect(linear(x, sizes)).toBeLessThan(0.9)
  }, 30_000)

  it('recovers sources whose means follow an observed variable by generalised contrastive learning', () => {
    const t = mul(arange(n), 40 / n) as Tensor
    const u = stack([sin(t) as Tensor, cos(mul(t, 1.7)) as Tensor], 1) as Tensor
    const s = add(u, mul(normal(key(3), [n, 2]), 0.4)) as Tensor
    const h = mix(s)
    const fitted = generalisedContrastiveLearning({ steps: 800 }).fit({ x: h, y: u })
    const got = meanCorrelationCoefficient(fitted.transform(h), s).value
    expect(got).toBeGreaterThan(0.95)
    expect(got).toBeGreaterThan(linear(h, s) + 0.03)
  }, 30_000)

  it('recovers autocorrelated sources by permutation-contrastive learning', () => {
    const noise = toArray(laplace(key(1), [n, 2])) as number[][]
    const rows: number[][] = []
    let state = [0, 0]
    for (let i = 0; i < n; i++) {
      state = state.map((v, j) => 0.8 * v + (noise[i]?.[j] ?? 0))
      rows.push(state)
    }
    const s = tensor(rows) as Tensor
    const h = mix(s)
    const fitted = permutationContrastiveLearning({ steps: 800 }).fit({ x: h })
    const got = meanCorrelationCoefficient(fitted.transform(h), s).value
    expect(got).toBeGreaterThan(0.95)
    expect(got).toBeGreaterThan(linear(h, s) + 0.03)
  }, 30_000)

  it('reports the features as it learns and keeps the network in the transform', () => {
    const run = runAlgorithm(contrastiveIcaAlgorithm({ x, u: data.y }, { steps: 3 }), { maxSteps: 10, seed: 0 })
    expect(run.state.iteration).toBe(3)
    expect(run.status).toBe('completed')
    const fitted = timeContrastiveLearning({ steps: 5 }).fit({ x, y: data.y as Tensor })
    expect(fitted.features(x).shape).toEqual([n, 2])
  })

  it('needs what its contrast is about', () => {
    expect(() => contrastiveIcaAlgorithm({ x }, { task: 'time' })).toThrow(/needs u/)
  })
})
