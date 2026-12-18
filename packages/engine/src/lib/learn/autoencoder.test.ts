import { describe, expect, it } from 'vitest'
import { digits } from '../datasets/index.ts'
import { pca } from '../decomposition/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  arange,
  asTensor,
  div,
  item,
  mean,
  mul,
  square,
  sub,
  type TensorLike,
  take,
  toFlat,
} from '../tensor/index.ts'
import { Log, type Stepped } from '../trace/index.ts'
import { autoencoder } from './autoencoder.ts'

const meanSquared = (a: TensorLike, b: TensorLike): number => item(mean(square(sub(asTensor(a), asTensor(b)))))

// Pixels in [0, 1].
const x = div(digits().x, 16)

describe('autoencoder', () => {
  it('when linear comes close to the error of PCA with as many components', () => {
    const projection = pca.with({ nComponents: 8 }).fit({ x })
    const rebuilt = projection.inverseTransform?.(projection.transform?.(x) ?? x) ?? x
    const best = meanSquared(x, rebuilt)
    const model = autoencoder({ code: 8, hidden: [] }).fit({ x }, { key: key(0) })
    const error = meanSquared(x, model.inverseTransform(model.transform(x)))
    // PCA is the least a linear code of this width can reach.
    expect(error).toBeGreaterThanOrEqual(best)
    expect(error).toBeLessThan(best * 1.05)
    expect(model.score?.({ x })).toBeCloseTo(-error, 12)
  })

  it('with noise in training takes noise out of rows it has not seen', () => {
    const train = take(x, arange(0, 1400), 0)
    const test = take(x, arange(1400, 1500), 0)
    const noisy = add(test, mul(0.3, normal(key(5), [100, 64])))
    const settings = { code: 16, epochs: 60 }
    const plain = autoencoder(settings).fit({ x: train }, { key: key(0) })
    const denoising = autoencoder({ ...settings, noise: 0.3 }).fit({ x: train }, { key: key(0) })
    const errorOf = (model: typeof plain, rows: TensorLike): number => meanSquared(model.predict?.(rows) ?? rows, test)
    expect(errorOf(denoising, noisy)).toBeLessThan(0.75 * errorOf(plain, noisy))
    // Its own inputs are clean again when it is asked: the same rows twice give the same answer.
    expect(toFlat(denoising.transform(test))).toEqual(toFlat(denoising.transform(test)))
  })

  it('zeroes inputs in training when asked, and fits from the same key to the same network', () => {
    const rows = take(x, arange(0, 100), 0)
    const settings = { code: 4, epochs: 2 }
    const make = (masking: number) => autoencoder({ ...settings, masking }).fit({ x: rows }, { key: key(1) })
    expect(toFlat(make(0.3).transform(rows))).toEqual(toFlat(make(0.3).transform(rows)))
    expect(toFlat(make(0.3).transform(rows))).not.toEqual(toFlat(make(0).transform(rows)))
  })

  it('takes the rows of a labelled dataset and leaves the labels out', () => {
    const data = digits()
    const model = autoencoder({ code: 3, epochs: 1 }).fit({ x: div(data.x, 16), y: data.y }, { key: key(0) })
    expect(model.predict?.(x).shape).toEqual([1797, 64])
    expect(model.featureNamesOut?.()).toEqual(['code0', 'code1', 'code2'])
  })

  it('reports the codes and the clean error while it trains, and the error of each query', () => {
    const rows = take(x, arange(0, 300), 0)
    const model = autoencoder({ code: 2, noise: 0.2, epochs: 2 }).withObservables({
      fit: { 'ae/error': true, 'ae/code': Log({ every: 3 }) },
      predict: 'all',
    })
    const fitted = model.fit({ x: rows }, { key: key(0) })
    const error = toFlat(fitted.observed['ae/error'].values)
    expect(error.at(-1)).toBeLessThan(error[0] ?? 0)
    const codes = fitted.observed['ae/code'] as Stepped<readonly { readonly shape: readonly number[] }[]>
    expect(codes.values.at(-1)?.shape).toEqual([256, 2])
    expect(toFlat(codes.steps)).toEqual([0, 3, 6])
    const q = fitted.query(rows)
    expect(toFlat(q.observed['query/code'])).toEqual(toFlat(fitted.transform(rows)))
    // The query answers with the code too, as every transformer's does.
    expect(toFlat(q.transformed)).toEqual(toFlat(fitted.transform(rows)))
    const perRow = toFlat(q.observed['query/error'])
    expect(perRow).toHaveLength(300)
    expect(perRow.reduce((a, b) => a + b, 0) / 300).toBeCloseTo(meanSquared(rows, q.predicted), 12)
  })

  it('comes back from its parameters', () => {
    const rows = take(x, arange(0, 50), 0)
    const estimator = autoencoder({ code: 3, epochs: 1, noise: 0.1 })
    const fitted = estimator.fit({ x: rows }, { key: key(0) })
    const revived = estimator.revive(fitted.params)
    expect(toFlat(revived.transform(rows))).toEqual(toFlat(fitted.transform(rows)))
  })

  it('refuses a code or a noise it cannot use', () => {
    expect(() => autoencoder({ code: 0 }).fit({ x: [[1, 2]] })).toThrow('code must be')
    expect(() => autoencoder({ masking: 1 }).fit({ x: [[1, 2]] })).toThrow('masking')
    expect(() => autoencoder({ noise: -1 }).fit({ x: [[1, 2]] })).toThrow('noise')
  })
})
