import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { xy } from '../../data/index.ts'
import { adam } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  full,
  item,
  logSoftmax,
  mul,
  softmax,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { fit } from '../training/fit.ts'
import type { BayesLinear } from './bayes-linear.ts'
import { bayesianMlp, GaussianNoiseHead, networkKl } from './bayes-network.ts'
import { bayesianElbo, categoricalLikelihood, gaussianLikelihood, klPenalty, klWarmup, meanNll } from './elbo.ts'

describe('networks of variational layers', () => {
  it('builds Bayesian layers with an activation between them and gives each its own initialisation', () => {
    const net = bayesianMlp([2, 3, 1], { key: key(0), priorScale: 0.5, estimator: 'flipout' })
    expect(net.layers.map((l) => l.kind)).toEqual(['BayesLinear', 'ReLU', 'BayesLinear'])
    const [first, , last] = net.layers as [BayesLinear, unknown, BayesLinear]
    expect([first.estimator, first.priorScale, last.estimator]).toEqual(['flipout', 0.5, 'flipout'])
    expect(net.parameterCount()).toBe(2 * (3 * 2 + 3) + 2 * (3 + 1))
    expect(() => bayesianMlp([2])).toThrow(/at least an input and an output/)
  })

  it('sums the closed-form KL of its layers', () => {
    const net = bayesianMlp([2, 3, 1], { key: key(0), priorScale: 0.5 })
    const [first, , last] = net.layers as [BayesLinear, unknown, BayesLinear]
    const params = net.params as Record<string, Record<string, Value>>
    const sum2 = item(first.kl(params['0'] as never)) + item(last.kl(params['2'] as never))
    expect(Math.abs(item(networkKl(net)) - sum2)).toBeLessThan(1e-12)
    expect(item(networkKl(net, net.params))).toBeCloseTo(sum2, 12)
  })

  it('appends a learned noise as log standard deviation columns', () => {
    const head = new GaussianNoiseHead(2, { initialNoise: 0.25 })
    const out = head.forward([
      [1, 2],
      [3, 4],
    ]) as Value
    expect(out.shape).toEqual([2, 4])
    expectClose(
      out,
      tensor([
        [1, 2, Math.log(0.25), Math.log(0.25)],
        [3, 4, Math.log(0.25), Math.log(0.25)],
      ]),
      1e-14,
    )
    expect(head.outputShape([5, 2])).toEqual([5, 4])
    expect(() => head.forward([[1, 2, 3]])).toThrow(/expected 2 features/)
    expect(() => new GaussianNoiseHead(1, { initialNoise: 0 })).toThrow(/must be positive/)
  })
})

describe('likelihoods', () => {
  const f = tensor([[0.3], [-1.2]])
  const target = tensor([0.1, 0.4])

  it('has the Gaussian log-density for a known noise and for the same noise learned', () => {
    const known = gaussianLikelihood({ noise: 0.5 })
    const learned = gaussianLikelihood()
    const direct = toFlat(known.logLikelihood(f, target)).map((v) => v)
    const manual = [0.1 - 0.3, 0.4 + 1.2].map((r) => -0.5 * Math.log(2 * Math.PI * 0.25) - (r * r) / (2 * 0.25))
    expectClose(direct, manual, 1e-12)
    const head = tensor([
      [0.3, Math.log(0.5)],
      [-1.2, Math.log(0.5)],
    ])
    expectClose(learned.logLikelihood(head, target), known.logLikelihood(f, target), 1e-12)
    expectClose(learned.meanOf(head), f, 1e-14)
    expectClose(known.noiseVariance(f), full([2, 1], 0.25), 1e-14)
    expectClose(learned.noiseVariance(head), full([2, 1], 0.25), 1e-12)
    expect(() => gaussianLikelihood({ noise: -1 })).toThrow(/must be positive/)
    expect(() => learned.logLikelihood(tensor([[1, 2, 3]]), tensor([1]))).toThrow(/even output width/)
  })

  it('has the curvature of the negative log-likelihood: the precision, and diag(p) - p p^T', () => {
    expectClose(gaussianLikelihood({ noise: 0.5 }).curvature(f), tensor([[[4]], [[4]]]), 1e-14)
    expect(() => gaussianLikelihood().curvature(tensor([[1, 2]]))).toThrow(/known noise/)
    const z = tensor([[0.2, -0.5, 1.1]])
    const lambda = categoricalLikelihood().curvature(z)
    const p = toFlat(softmax(z, -1))
    const manual = [0, 1, 2].flatMap((i) =>
      [0, 1, 2].map((j) => (i === j ? (p[i] ?? 0) : 0) - (p[i] ?? 0) * (p[j] ?? 0)),
    )
    expectClose(lambda, manual, 1e-14)
    // the curvature of the negative log-likelihood has zero row sums for a softmax
    for (const row of toArray(lambda) as number[][][])
      for (const r of row) expect(Math.abs(r.reduce((a, b) => a + b, 0))).toBeLessThan(1e-15)
  })

  it('has the categorical log-probability of the target class', () => {
    const logits = tensor([
      [1, 2, 3],
      [0, 0, 0],
    ])
    const ll = categoricalLikelihood().logLikelihood(logits, tensor([2, 1]))
    const lp = toArray(logSoftmax(logits, -1)) as number[][]
    expectClose(ll, [lp[0]?.[2] ?? 0, lp[1]?.[1] ?? 0], 1e-14)
    expectClose(categoricalLikelihood().meanOf(logits), logits, 0)
  })
})

describe('the loss pieces of Bayes by Backprop', () => {
  const net = bayesianMlp([1, 4, 1], { key: key(0), priorScale: 1.5, initialScale: 0.2 })
  const x = normal(key(1), [12, 1])
  const y = normal(key(2), [12])
  const likelihood = gaussianLikelihood({ noise: 0.3 })

  it('has a warm-up that rises linearly to one and stays there', () => {
    expect([0, 25, 50, 100, 1000].map(klWarmup(100))).toEqual([0, 0.25, 0.5, 1, 1])
    expect(() => klWarmup(0)).toThrow(/steps must be positive/)
  })

  it('has meanNll plus the KL penalty equal to the negative ELBO per row on a full batch', () => {
    const k = key(3)
    const output = net.apply(net.params, x, { train: true, key: k })
    const perRow = add(meanNll(likelihood)(output, y), klPenalty(net, { dataSize: 12 })(net.params, 0))
    const terms = bayesianElbo(net, net.params, { x, y }, { likelihood, key: k })
    expect(Math.abs(item(perRow) - item(terms.loss) / 12)).toBeLessThan(1e-12)
    expect(Math.abs(item(terms.elbo) + item(terms.loss))).toBeLessThan(1e-12)
  })

  it('weights the KL penalty by a number or a schedule of the step', () => {
    const kl = item(networkKl(net))
    expect(item(klPenalty(net, { dataSize: 4, klWeight: 0.5 })(net.params, 7))).toBeCloseTo((0.5 * kl) / 4, 12)
    const scheduled = klPenalty(net, { dataSize: 4, klWeight: klWarmup(10) })
    expect(item(scheduled(net.params, 5))).toBeCloseTo((0.5 * kl) / 4, 12)
    expect(item(scheduled(net.params, 20))).toBeCloseTo(kl / 4, 12)
    expect(() => klPenalty(net, { dataSize: 0 })).toThrow(/dataSize must be positive/)
  })

  it('is given the step by fit, so the weight can change during training', () => {
    const model = bayesianMlp([1, 2, 1], { key: key(4) })
    const steps: number[] = []
    fit(model, xy(x, y), {
      loss: meanNll(likelihood),
      penalty: (_, step) => {
        steps.push(step)
        return tensor(0)
      },
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 2,
      batchSize: 6,
      key: key(5),
    })
    expect(steps).toEqual([0, 1, 2, 3])
  })

  it('trains a network with minibatches: the loss falls and the ELBO of the whole set rises', () => {
    const model = bayesianMlp([1, 6, 1], { key: key(6), initialScale: 0.1 })
    const data = xy(x, mul(x, 0.8))
    const elboAt = (params: typeof model.params): number =>
      item(bayesianElbo(model, params, { x, y: mul(x, 0.8) }, { likelihood, key: key(9) }).elbo)
    const before = elboAt(model.params)
    const r = fit(model, data, {
      loss: meanNll(likelihood),
      penalty: klPenalty(model, { dataSize: 12 }),
      optimizer: adam({ learningRate: 0.02 }),
      epochs: 120,
      batchSize: 4,
      key: key(7),
    })
    expect(r.status).toBe('completed')
    expect(elboAt(r.params)).toBeGreaterThan(before + 20)
    expect(item(sum(tensor(r.losses.slice(-5))))).toBeLessThan(item(sum(tensor(r.losses.slice(0, 5)))))
  })
})
