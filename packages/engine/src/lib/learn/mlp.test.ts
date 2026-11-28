import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { moons } from '../datasets/index.ts'
import { multinomial } from '../linear/index.ts'
import { key, normal } from '../random/index.ts'
import { add, asTensor, concat, mul, sum, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { metricSeries } from '../trace/index.ts'
import { mlpClassifier } from './mlp.ts'

const rows = 40
const blobs = {
  x: concat(
    [add(mul(normal(key(1), [rows / 2, 2]), 0.3), [-2, 0]), add(mul(normal(key(2), [rows / 2, 2]), 0.3), [2, 0])],
    0,
  ),
  y: concat([mul(sum(normal(key(3), [rows / 2, 1]), 1), 0), add(mul(sum(normal(key(4), [rows / 2, 1]), 1), 0), 1)], 0),
}
const curved = generate(moons, { knobs: { n: 60, noise: 0.05 }, key: key(5) }).data

const accuracy = (predicted: Tensor, labels: Tensor): number => {
  const p = toFlat(predicted)
  const y = toFlat(labels)
  return p.filter((v, i) => v === y[i]).length / y.length
}

describe('mlpClassifier', () => {
  it('gives class probabilities that sum to one, one column per class label', () => {
    const y = asTensor(toFlat(curved.y).map((v, i) => (i % 3 === 0 ? 7 : v === 0 ? 3 : 5)))
    const fitted = mlpClassifier({ hidden: [6], epochs: 5 }).fit({ x: curved.x, y }, { key: key(6) })
    const p = fitted.predictProba?.(curved.x) as Tensor
    expect(p.shape).toEqual([60, 3])
    for (const total of toFlat(sum(p, 1))) expect(total).toBeCloseTo(1, 12)
    expect(fitted.classes).toEqual([3, 5, 7])
    expect(new Set(toFlat(fitted.predict?.(curved.x) as Tensor)).size).toBeGreaterThan(0)
    expect([3, 5, 7]).toEqual(expect.arrayContaining(toFlat(fitted.predict?.(curved.x) as Tensor)))
  })

  it('learns two separated blobs with Adam over minibatches', () => {
    const fitted = mlpClassifier({ hidden: [8], learningRate: 0.01, epochs: 40, batchSize: 10 }).fit(blobs, {
      key: key(7),
    })
    expect(accuracy(fitted.predict?.(blobs.x) as Tensor, blobs.y as Tensor)).toBe(1)
  })

  it('learns the moons, which no linear boundary separates, with L-BFGS', () => {
    const linear = mlpClassifier({ hidden: [], solver: 'lbfgs', epochs: 200 }).fit(curved, { key: key(8) })
    const fitted = mlpClassifier({ hidden: [16], activation: 'tanh', solver: 'lbfgs', epochs: 300 }).fit(curved, {
      key: key(8),
    })
    expect(accuracy(linear.predict?.(curved.x) as Tensor, curved.y)).toBeLessThan(0.95)
    expect(accuracy(fitted.predict?.(curved.x) as Tensor, curved.y)).toBe(1)
  })

  it('is determined by its key', () => {
    const net = mlpClassifier({ hidden: [5], epochs: 3, batchSize: 16 })
    const a = toArray(net.fit(curved, { key: key(9) }).predictProba?.(curved.x) as Tensor)
    const b = toArray(net.fit(curved, { key: key(9) }).predictProba?.(curved.x) as Tensor)
    const c = toArray(net.fit(curved, { key: key(10) }).predictProba?.(curved.x) as Tensor)
    expect(a).toEqual(b)
    expect(a).not.toEqual(c)
  })

  it('without hidden layers is multinomial logistic regression with the penalty alpha / n', () => {
    // The penalised softmax objective is strictly convex in the weights, so L-BFGS reaches the one optimum that
    // linear/multinomial (scikit-learn parity, alpha |W|^2 / 2 on the mean loss) finds by Newton's method.
    const alpha = 0.5
    const n = 60
    const fitted = mlpClassifier({ hidden: [], solver: 'lbfgs', alpha, epochs: 500, tol: 1e-10 }).fit(curved, {
      key: key(11),
    })
    const reference = multinomial({ alpha: alpha / n, tol: 1e-12 }).fit(curved)
    const p = toFlat(fitted.predictProba?.(curved.x) as Tensor)
    const q = toFlat(reference.predictProba(curved.x))
    // L-BFGS stops on a relative reduction of 2.2e-9 (scipy's default ftol, which scikit-learn keeps), which bounds the
    // agreement with Newton's optimum to about 1e-6.
    for (const [i, v] of p.entries()) expect(Math.abs(v - (q[i] ?? 0))).toBeLessThan(5e-6)
  })

  it('is a trainer: a session steps the training and the tape has the loss', () => {
    const s = mlpClassifier({ hidden: [4], learningRate: 0.05, epochs: 4, batchSize: 20 }).session(curved, {
      key: key(12),
    })
    s.advance({ steps: 12 })
    expect(s.t).toBe(12)
    expect(s.status).toBe('completed')
    expect(s.fittedAt(s.t).predictProba).toBeDefined()
    const losses = metricSeries(s.run(), 'train/loss').values
    expect(losses).toHaveLength(12)
    expect(losses.at(-1)).toBeLessThan(losses[0] ?? 0)
  })
})
