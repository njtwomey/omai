import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, sliceAxis, sum, take, tensor, toFlat, type Value } from '../../tensor/index.ts'
import type { Params } from '../module/module.ts'
import { PerceiverDecoder, PerceiverEncoder } from './perceiver.ts'

const input = (n: number, d: number, seed: number, batch = 2): Value => normal(key(seed), [batch, n, d])
const close = (a: Value, b: Value, digits = 10): void => {
  const [x, y] = [toFlat(a), toFlat(b)]
  expect(x.length).toBe(y.length)
  x.forEach((v, i) => {
    expect(v).toBeCloseTo(y[i] as number, digits)
  })
}

describe('PerceiverEncoder', () => {
  it('returns the latent array whatever the length of the input, with parameters that do not depend on it', () => {
    const encoder = new PerceiverEncoder(5, { latents: 6, width: 8, heads: 2, latentLayers: 1, key: key(0) })
    expect(encoder.forward(input(17, 5, 1)).shape).toEqual([2, 6, 8])
    expect(encoder.forward(input(40, 5, 2)).shape).toEqual([2, 6, 8])
    expect(encoder.forward(input(1, 5, 3)).shape).toEqual([2, 6, 8])
    expect(() => encoder.forward(input(9, 4, 4))).toThrow(/expected an input/)
  })

  it('does not depend on the order of the input rows, because the input carries no positions', () => {
    const encoder = new PerceiverEncoder(5, {
      latents: 4,
      width: 8,
      heads: 2,
      crossAttends: 2,
      latentLayers: 1,
      key: key(0),
    })
    const x = input(9, 5, 1)
    const order = [4, 0, 8, 2, 6, 1, 7, 3, 5]
    close(encoder.forward(x), encoder.forward(take(x, order, 1)))
  })

  it('treats the same input the same way in every batch row and different inputs differently', () => {
    const encoder = new PerceiverEncoder(3, { latents: 4, width: 8, key: key(0) })
    const row = input(6, 3, 1, 1)
    const out = encoder.forward(add(row, tensor([[[0]], [[0]]])))
    close(sliceAxis(out, 0, 0, 1), sliceAxis(out, 0, 1, 2))
    const other = encoder.forward(input(6, 3, 2, 1))
    expect(toFlat(other).some((v, i) => Math.abs(v - (toFlat(out)[i] as number)) > 1e-3)).toBe(true)
  })

  it('ignores masked-out input rows exactly as if they were not there', () => {
    const encoder = new PerceiverEncoder(5, { latents: 4, width: 8, heads: 2, latentLayers: 1, key: key(0) })
    const x = input(10, 5, 1)
    const mask = tensor([
      Array.from({ length: 10 }, (_, i) => (i < 7 ? 1 : 0)),
      Array.from({ length: 10 }, (_, i) => (i < 7 ? 1 : 0)),
    ])
    close(encoder.forward({ x, mask }), encoder.forward(sliceAxis(x, 1, 0, 7)))
  })

  it('shares the weights of the repeats: the first read has its own, the rest one set, and every repeat the same latent layers', () => {
    const shared = new PerceiverEncoder(5, {
      latents: 4,
      width: 8,
      heads: 2,
      crossAttends: 3,
      latentLayers: 1,
      shareWeights: true,
      key: key(0),
    })
    const separate = new PerceiverEncoder(5, {
      latents: 4,
      width: 8,
      heads: 2,
      crossAttends: 3,
      latentLayers: 1,
      key: key(1),
    })
    expect(shared.parameterCount()).toBeLessThan(separate.parameterCount())
    const cross = shared.params['cross'] as Params
    const latent = shared.params['latent'] as Params
    const unrolled: Params = {
      latents: shared.params['latents'] as Value,
      cross: { 0: cross['0'], 1: cross['1'], 2: cross['1'] },
      latent: { 0: latent['0'], 1: latent['0'], 2: latent['0'] },
    }
    const x = input(8, 5, 5)
    close(shared.apply(shared.params, x), separate.apply(unrolled, x))
  })

  it('trains the latents: the output has a gradient with respect to them', () => {
    const encoder = new PerceiverEncoder(3, { latents: 4, width: 8, key: key(0) })
    const x = input(6, 3, 1)
    const { grad } = valueAndGrad((p: Params) => sum(encoder.apply(p, x)))(encoder.params)
    const g = toFlat((grad as Params)['latents'] as Value)
    expect(g).toHaveLength(32)
    expect(g.every(Number.isFinite)).toBe(true)
    expect(g.some((v) => Math.abs(v) > 1e-8)).toBe(true)
  })

  it('refuses sizes that are not positive integers', () => {
    expect(() => new PerceiverEncoder(5, { latents: 0, width: 8 })).toThrow(/latents/)
    expect(() => new PerceiverEncoder(5, { latents: 2, width: 8, latentLayers: -1 })).toThrow(/latentLayers/)
  })
})

describe('PerceiverDecoder', () => {
  it('gives one output per query, whatever the number of queries', () => {
    const decoder = new PerceiverDecoder(8, { queryDim: 6, outputDim: 3, heads: 2, key: key(0) })
    const latents = input(4, 8, 1)
    expect(decoder.forward({ latents, queries: input(10, 6, 2) }).shape).toEqual([2, 10, 3])
    expect(decoder.forward({ latents, queries: input(1, 6, 3) }).shape).toEqual([2, 1, 3])
  })

  it('answers each query on its own: permuting the queries permutes the outputs', () => {
    const decoder = new PerceiverDecoder(8, { queryDim: 6, outputDim: 3, heads: 2, key: key(0) })
    const latents = input(4, 8, 1)
    const queries = input(7, 6, 2)
    const order = [3, 6, 0, 5, 1, 4, 2]
    close(
      decoder.forward({ latents, queries: take(queries, order, 1) }),
      take(decoder.forward({ latents, queries }), order, 1),
    )
  })

  it('reads an encoder end to end', () => {
    const encoder = new PerceiverEncoder(5, { latents: 4, width: 8, heads: 2, key: key(0) })
    const decoder = new PerceiverDecoder(8, { queryDim: 4, outputDim: 2, key: key(1) })
    const latents = encoder.forward(input(30, 5, 1))
    expect(decoder.forward({ latents, queries: input(3, 4, 2) }).shape).toEqual([2, 3, 2])
  })
})
