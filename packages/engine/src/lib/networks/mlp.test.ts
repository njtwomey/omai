import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { moons } from '../datasets/index.ts'
import { multinomial } from '../linear/index.ts'
import { solve } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  eye,
  linspace,
  matmul,
  mean,
  mul,
  reshape,
  sin,
  stack,
  sub,
  sum,
  type Tensor,
  toArray,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import { metricSeries } from '../trace/index.ts'
import { mlpClassifier, mlpRegressor } from './mlp.ts'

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

describe('mlpRegressor', () => {
  // Three features and a linear target with noise; a sine curve on one feature for the nonlinear case.
  const x = normal(key(21), [40, 3])
  const y = add(add(toFlat(matmul(x, [1, -2, 0.5])), 0.3), mul(normal(key(22), [40]), 0.1))
  const linear = { x, y }
  const t1 = reshape(linspace(-3, 3, 50), [50, 1])
  const wave = { x: t1, y: reshape(sin(t1), [50]) }

  it('without hidden layers and with L-BFGS is ridge regression (the closed form of scikit-learn Ridge)', () => {
    // Half the mean squared error plus alpha |w|^2 / (2 n) has the minimiser of |y - X w - b|^2 + alpha |w|^2:
    // w = (Xc' Xc + alpha I)^-1 Xc' yc on the centred data and b = mean(y) - mean(x) w.
    const alpha = 3
    const fitted = mlpRegressor({ hidden: [], solver: 'lbfgs', alpha, epochs: 500, tol: 1e-10 }).fit(linear, {
      key: key(23),
    })
    const xc = sub(x, mean(x, 0))
    const yc = sub(y, mean(y))
    const w = solve(add(matmul(transpose(xc), xc), mul(eye(3), alpha)), matmul(transpose(xc), yc))
    const b = sub(mean(y), matmul(mean(x, 0), w))
    const reference = toFlat(add(matmul(x, w), b))
    const predicted = toFlat(fitted.predict?.(x) as Tensor)
    expect(predicted).toHaveLength(40)
    // L-BFGS stops on scipy's relative reduction of 2.2e-9 (scikit-learn keeps it), which bounds the agreement to a few
    // parts in a million of the targets' scale.
    const scale = Math.max(...reference.map(Math.abs))
    const worst = Math.max(...predicted.map((v, i) => Math.abs(v - (reference[i] ?? 0))))
    expect(worst / scale).toBeLessThan(5e-6)
  })

  it('fits a curve that no line fits, and scores it by R^2', () => {
    const line = mlpRegressor({ hidden: [], solver: 'lbfgs', epochs: 200 }).fit(wave, { key: key(24) })
    const net = mlpRegressor({ hidden: [16], activation: 'tanh', solver: 'lbfgs', epochs: 300 }).fit(wave, {
      key: key(24),
    })
    expect(line.score?.(wave) ?? 1).toBeLessThan(0.9)
    expect(net.score?.(wave) ?? 0).toBeGreaterThan(0.99)
  })

  it('gives one output per target column', () => {
    const two = { x, y: stack([y, mul(y, -1)], 1) }
    const fitted = mlpRegressor({ hidden: [4], epochs: 2, batchSize: 10 }).fit(two, { key: key(25) })
    const predicted = fitted.predict?.(x) as Tensor
    expect(predicted.shape).toEqual([40, 2])
    expect(fitted.params.outputs).toBe(2)
  })

  it('is a trainer: a session steps the training, the tape has the loss and the validation rmse', () => {
    const s = mlpRegressor({
      hidden: [8],
      learningRate: 0.05,
      epochs: 5,
      batchSize: 8,
      validationFraction: 0.2,
    }).session(linear, { key: key(26) })
    s.advance({ steps: 20 })
    expect(s.status).toBe('completed')
    const losses = metricSeries(s.run(), 'train/loss').values
    expect(losses).toHaveLength(20)
    expect(losses.at(-1)).toBeLessThan(losses[0] ?? 0)
    expect(metricSeries(s.run(), 'eval/rmse').values).toHaveLength(5)
  })

  it('is determined by its key', () => {
    const net = mlpRegressor({ hidden: [5], epochs: 2, batchSize: 16 })
    const a = toArray(net.fit(linear, { key: key(27) }).predict?.(x) as Tensor)
    const b = toArray(net.fit(linear, { key: key(27) }).predict?.(x) as Tensor)
    const c = toArray(net.fit(linear, { key: key(28) }).predict?.(x) as Tensor)
    expect(a).toEqual(b)
    expect(a).not.toEqual(c)
  })

  it('returns a training that diverged, with the curve up to where the loss stopped being a number', () => {
    const net = mlpRegressor({ hidden: [8], solver: 'gradient', optimiser: 'sgd', learningRate: 1, epochs: 40 })
    const steep = { x: linear.x, y: mul(asTensor(linear.y), 1000) }
    const fitted = net.fit(steep, { key: key(29) })
    expect(fitted.run.events.find((e) => e.type === 'end')).toMatchObject({ status: 'diverged' })
    const curves = fitted.exposition.find((r) => r.kind === 'curves')
    expect(curves?.kind).toBe('curves')
    for (const s of curves?.kind === 'curves' ? curves.series : []) {
      expect(s.y.length).toBeGreaterThan(0)
      for (const v of s.y) expect(Number.isFinite(v)).toBe(true)
    }
  })
})
