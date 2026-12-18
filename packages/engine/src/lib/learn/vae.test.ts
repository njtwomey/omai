import { describe, expect, it } from 'vitest'
import { digits } from '../datasets/index.ts'
import { key, normal } from '../random/index.ts'
import { add, asTensor, matmul, mul, sliceAxis, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { variationalAutoencoder, vectorQuantisedAutoencoder } from './vae.ts'

/** Rows of 8 features that lie, but for a little noise, on a plane: two numbers are all there is to know of a row. */
const weights = mul(normal(key(2), [2, 8]), 0.7)
const plane = (seed: number, n: number): Tensor =>
  add(matmul(normal(key(seed), [n, 2]), weights), mul(normal(key(seed + 1), [n, 8]), 0.05)) as Tensor
const rows = plane(1, 256)
const held = plane(11, 100)
/** Rows of the same spread in every feature that do not lie on the plane. */
const off = mul(normal(key(21), [100, 8]), 0.79) as Tensor

const spread = { latent: 6, hidden: [32], outputNoise: 0.2, epochs: 100, batchSize: 64, learningRate: 0.01 }

/** The share of pairs in which the second score is above the first: 1 tells the two sets apart completely. */
const above = (low: Tensor, high: Tensor): number => {
  const a = Array.from(toFlat(low))
  const b = Array.from(toFlat(high))
  return b.reduce((wins, v) => wins + a.filter((u) => u < v).length, 0) / (a.length * b.length)
}

const last = (values: { readonly values: unknown }): number => Array.from(toFlat(values.values as Tensor)).at(-1) ?? NaN

describe('variationalAutoencoder', () => {
  const watched = (beta: number) =>
    variationalAutoencoder({ ...spread, beta })
      .withObservables({ fit: { 'vae/activeUnits': true, 'vae/reconstruction': true, 'vae/kl': true } })
      .fit({ x: rows })
  const loose = watched(1)
  const tight = watched(100)

  it('uses as many latent units as the rows have dimensions', () => {
    expect(last(loose.observed['vae/activeUnits'])).toBe(2)
    expect(last(loose.observed['vae/reconstruction'])).toBeLessThan(0.02)
  })

  it('collapses every unit onto the prior at a high beta, and rebuilds no better than the mean row', () => {
    expect(last(tight.observed['vae/activeUnits'])).toBe(0)
    expect(last(tight.observed['vae/kl'])).toBeLessThan(0.05)
    // The mean squared deviation of the features from their means is 0.62.
    expect(last(tight.observed['vae/reconstruction'])).toBeGreaterThan(0.55)
    expect(last(loose.observed['vae/kl'])).toBeGreaterThan(2)
  })

  it('scores rows off the plane as anomalies', () => {
    expect(above(loose.anomalyScore(held), loose.anomalyScore(off))).toBeGreaterThan(0.99)
    expect(loose.score({ x: held })).toBeGreaterThan(-0.02)
  })

  it('gives codes, rebuilds from them, samples and comes back from its parameters', () => {
    expect(loose.transform(held).shape).toEqual([100, 6])
    expect(toArray(loose.inverseTransform(loose.transform(held)))).toEqual(toArray(loose.predict(held)))
    expect(loose.sample(5).shape).toEqual([5, 8])
    expect(toArray(loose.sample(5, { key: key(3) }))).toEqual(toArray(loose.sample(5, { key: key(3) })))
    const again = variationalAutoencoder({ ...spread, beta: 1 }).revive(loose.params)
    expect(toArray(again.anomalyScore(held))).toEqual(toArray(loose.anomalyScore(held)))
  })

  it('records the posterior and the error of a query, and changes nothing by recording', () => {
    const settings = { ...spread, epochs: 3 }
    const plain = variationalAutoencoder(settings).fit({ x: rows })
    const seen = variationalAutoencoder(settings).withObservables({ fit: 'all', predict: 'all' }).fit({ x: rows })
    expect(seen.params).toEqual(plain.params)
    const query = seen.query(held)
    expect(toArray(query.observed['query/mean'])).toEqual(toArray(seen.transform(held)))
    expect(query.observed['query/logVariance'].shape).toEqual([100, 6])
    expect(toArray(query.observed['query/error'])).toEqual(toArray(seen.anomalyScore(held)))
  })

  it('refuses settings it cannot use', () => {
    expect(() => variationalAutoencoder({ latent: 0 }).fit({ x: rows })).toThrow(/latent/)
    expect(() => variationalAutoencoder({ beta: -1 }).fit({ x: rows })).toThrow(/beta/)
  })
})

describe('vectorQuantisedAutoencoder', () => {
  const settings = { codes: 16, slots: 2, codeWidth: 4, hidden: [32], epochs: 100, batchSize: 64, learningRate: 0.01 }
  const fitted = vectorQuantisedAutoencoder(settings).withObservables({ fit: 'all', predict: 'all' }).fit({ x: rows })

  it('writes a row as a few codes and rebuilds it from them', () => {
    const codes = fitted.codes(held)
    expect(codes.shape).toEqual([100, 2])
    expect(Math.max(...toFlat(codes))).toBeLessThan(16)
    expect(fitted.transform(held).shape).toEqual([100, 8])
    expect(toArray(fitted.inverseTransform(fitted.transform(held)))).toEqual(toArray(fitted.predict(held)))
    expect(last(fitted.observed['vq/reconstruction'])).toBeLessThan(0.05)
    expect(last(fitted.observed['vq/perplexity'])).toBeGreaterThan(4)
    const query = fitted.query(held)
    expect(toArray(query.observed['query/codes'])).toEqual(toArray(codes))
    expect(toArray(query.observed['query/error'])).toEqual(toArray(fitted.anomalyScore(held)))
  })

  it('scores rows off the plane as anomalies', () => {
    expect(above(fitted.anomalyScore(held), fitted.anomalyScore(off))).toBeGreaterThan(0.95)
  })

  it('comes back from its parameters', () => {
    const again = vectorQuantisedAutoencoder(settings).revive(fitted.params)
    expect(toArray(again.codes(held))).toEqual(toArray(fitted.codes(held)))
    expect(toArray(again.anomalyScore(held))).toEqual(toArray(fitted.anomalyScore(held)))
  })

  it('leaves codes dead when they start away from what the encoder makes', () => {
    const images = sliceAxis(mul(asTensor(digits().x), 1 / 16), 0, 0, 600) as Tensor
    const used = (start: 'data' | 'uniform') => {
      const model = vectorQuantisedAutoencoder({ start, codes: 64, slots: 4, codeWidth: 8, epochs: 30 })
        .withObservables({ fit: { 'vq/usage': true } })
        .fit({ x: images })
      const usage = model.observed['vq/usage'].values as unknown as readonly Tensor[]
      return Array.from(toFlat(usage.at(-1) as Tensor)).filter((share) => share > 0).length
    }
    expect(used('data')).toBeGreaterThan(45)
    expect(used('uniform')).toBeLessThan(35)
  })

  it('starts when there are fewer rows than codes', () => {
    const few = sliceAxis(rows, 0, 0, 4) as Tensor
    expect(vectorQuantisedAutoencoder({ codes: 16, slots: 1, epochs: 2 }).fit({ x: few }).codes(few).shape).toEqual([
      4, 1,
    ])
  })
})
