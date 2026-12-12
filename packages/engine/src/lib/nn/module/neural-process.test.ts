import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { concat, item, mean, reshape, sliceAxis, tensor, toFlat, type Value } from '../../tensor/index.ts'
import type { Params } from './module.ts'
import { latentKl, neuralProcess } from './neural-process.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 10): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}
const context = {
  x: [[-1], [0.2], [0.9], [1.5]],
  y: [[0.3], [-0.4], [0.8], [0.1]],
}
const permuted = { x: [[0.9], [-1], [1.5], [0.2]], y: [[0.8], [0.3], [0.1], [-0.4]] }
const targets = [[-0.5], [0.4], [1.2]]

describe('neuralProcess (conditional)', () => {
  const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, key: key(0) })

  it('predicts one Gaussian per target, for one task or a batch of tasks', () => {
    const one = model.apply(model.params, context, targets)
    expect(one.mean.shape).toEqual([3, 1])
    expect(one.std.shape).toEqual([3, 1])
    const batchContext = { x: normal(key(1), [5, 4, 1]), y: normal(key(2), [5, 4, 1]) }
    const many = model.apply(model.params, batchContext, normal(key(3), [5, 3, 1]))
    expect(many.mean.shape).toEqual([5, 3, 1])
    // A batch of one task is the same as the task alone.
    const asBatch = model.apply(
      model.params,
      { x: reshape(tensor(context.x), [1, 4, 1]), y: reshape(tensor(context.y), [1, 4, 1]) },
      reshape(tensor(targets), [1, 3, 1]),
    )
    close(flat(asBatch.mean), flat(one.mean), 12)
  })

  it('is the decoder of the target input and the mean representation of the pairs, written out', () => {
    const p = model.params
    const pairs = concat([tensor(context.x), tensor(context.y)], 1)
    const r = mean(model.encoder.apply(p['encoder'] as Params, pairs), 0)
    const rows = concat(
      [tensor(targets), concat([reshape(r, [1, -1]), reshape(r, [1, -1]), reshape(r, [1, -1])], 0)],
      1,
    )
    const out = model.decoder.apply(p['decoder'] as Params, rows)
    const expectedMean = flat(sliceAxis(out, 1, 0, 1))
    const expectedStd = flat(sliceAxis(out, 1, 1, 2)).map((raw) => 0.01 + 0.99 * Math.log1p(Math.exp(raw)))
    const got = model.apply(p, context, targets)
    close(flat(got.mean), expectedMean, 10)
    close(flat(got.std), expectedStd, 10)
  })

  it('does not depend on the order of the context, and keeps the standard deviation above its floor', () => {
    const a = model.apply(model.params, context, targets)
    const b = model.apply(model.params, permuted, targets)
    close(flat(a.mean), flat(b.mean), 10)
    close(flat(a.std), flat(b.std), 10)
    expect(Math.min(...flat(a.std))).toBeGreaterThan(0.01)
    const floor = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, minStd: 0.5, key: key(0) })
    expect(Math.min(...flat(floor.apply(floor.params, context, targets).std))).toBeGreaterThan(0.5)
  })

  it('handles several output dimensions and counts its parameters', () => {
    const wide = neuralProcess({ xDim: 2, yDim: 3, hidden: [6, 5], representation: 4, key: key(1) })
    const out = wide.apply(
      wide.params,
      { x: normal(key(2), [4, 2]), y: normal(key(3), [4, 3]) },
      normal(key(4), [2, 2]),
    )
    expect(out.mean.shape).toEqual([2, 3])
    // Encoder 5 -> 6 -> 5 -> 4, decoder 6 -> 6 -> 5 -> 6, each layer weights plus biases.
    const layer = (i: number, o: number): number => i * o + o
    expect(wide.parameterCount()).toBe(
      layer(5, 6) + layer(6, 5) + layer(5, 4) + layer(6, 6) + layer(6, 5) + layer(5, 6),
    )
  })

  it('refuses sets of the wrong width, an empty context and a latent query without a latent variable', () => {
    expect(() => model.apply(model.params, { x: [[0, 1]], y: [[0]] }, targets)).toThrow(/expected x/)
    expect(() => model.apply(model.params, context, [[0, 1]])).toThrow(/targets must be/)
    expect(() => model.apply(model.params, { x: [], y: [] } as never, targets)).toThrow()
    expect(() => model.latentDistribution(model.params, context)).toThrow(/no latent variable/)
    expect(() => neuralProcess({ xDim: 0, yDim: 1 })).toThrow(/positive integers/)
  })
})

describe('neuralProcess (attentive)', () => {
  const attentive = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, aggregate: 'attention', key: key(0) })
  const plain = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, key: key(0) })

  it('has the weights of a mean-aggregating model plus the key network', () => {
    expect(Object.keys(attentive.params).sort()).toEqual(['decoder', 'encoder', 'keys'])
    expect(attentive.parameterCount()).toBeGreaterThan(plain.parameterCount())
  })

  it('reduces to the mean aggregator for a single context pair, whose attention weight is one', () => {
    const single = { x: [[0.2]], y: [[-0.4]] }
    const a = attentive.apply(attentive.params, single, targets)
    const b = plain.apply(
      { encoder: attentive.params['encoder'], decoder: attentive.params['decoder'] },
      single,
      targets,
    )
    close(flat(a.mean), flat(b.mean), 10)
    close(flat(a.std), flat(b.std), 10)
  })

  it('gives each target its own representation, and ignores the order of the context', () => {
    const a = attentive.apply(attentive.params, context, targets)
    const b = attentive.apply(attentive.params, permuted, targets)
    close(flat(a.mean), flat(b.mean), 10)
    const m = attentive.apply(attentive.params, context, targets).mean
    const withoutAttention = plain.apply(
      { encoder: attentive.params['encoder'], decoder: attentive.params['decoder'] },
      context,
      targets,
    ).mean
    expect(Math.max(...flat(m).map((v, i) => Math.abs(v - (flat(withoutAttention)[i] ?? 0))))).toBeGreaterThan(1e-6)
  })
})

describe('neuralProcess (latent)', () => {
  const model = neuralProcess({ xDim: 1, yDim: 1, hidden: 8, latent: 3, key: key(0) })

  it('has a Gaussian over the latent variable, with the standard deviation in (0.1, 1), that ignores the order of the pairs', () => {
    const q = model.latentDistribution(model.params, context)
    expect(q.mean.shape).toEqual([3])
    for (const s of flat(q.std)) {
      expect(s).toBeGreaterThan(0.1)
      expect(s).toBeLessThan(1)
    }
    const r = model.latentDistribution(model.params, permuted)
    close(flat(q.mean), flat(r.mean), 10)
    close(flat(q.std), flat(r.std), 10)
  })

  it('decodes with the mean of the Gaussian unless given a key or a sample', () => {
    const q = model.latentDistribution(model.params, context)
    const byDefault = model.apply(model.params, context, targets)
    const byMean = model.apply(model.params, context, targets, { z: q.mean })
    close(flat(byDefault.mean), flat(byMean.mean), 12)
    const drawn = model.apply(model.params, context, targets, { key: key(7) })
    const again = model.apply(model.params, context, targets, { key: key(7) })
    const other = model.apply(model.params, context, targets, { key: key(8) })
    close(flat(drawn.mean), flat(again.mean), 12)
    expect(Math.max(...flat(drawn.mean).map((v, i) => Math.abs(v - (flat(other.mean)[i] ?? 0))))).toBeGreaterThan(1e-8)
  })

  it('is the KL between diagonal Gaussians summed over the latent dimensions', () => {
    expect(
      item(latentKl({ mean: tensor([1]), std: tensor([1]) }, { mean: tensor([0]), std: tensor([1]) })),
    ).toBeCloseTo(0.5, 12)
    // KL(N(0, 4) || N(0, 1)) = log(1/2) + (4 + 0) / 2 - 1/2.
    const expected = Math.log(0.5) + 2 - 0.5
    expect(
      item(latentKl({ mean: tensor([0]), std: tensor([2]) }, { mean: tensor([0]), std: tensor([1]) })),
    ).toBeCloseTo(expected, 12)
    const sumOfTwo = latentKl(
      { mean: tensor([1, 0]), std: tensor([1, 2]) },
      { mean: tensor([0, 0]), std: tensor([1, 1]) },
    )
    expect(item(sumOfTwo)).toBeCloseTo(0.5 + expected, 12)
  })
})
