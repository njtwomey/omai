import { describe, expect, it } from 'vitest'
import { kMeans } from '../cluster/index.ts'
import { standardScaler } from '../learn/preprocessing/index.ts'
import { estimatorFactory, estimatorOptions } from './options.ts'

describe('estimatorOptions', () => {
  it('applies the changes over the base, or through the update', () => {
    expect(estimatorOptions('demo', { k: 3, tol: 1e-4 }, { k: 5 })).toEqual({ k: 5, tol: 1e-4 })
    expect(estimatorOptions('demo', { k: 3 }, undefined)).toEqual({ k: 3 })
    expect(estimatorOptions('demo', { k: 3 }, { k: 4 }, (h, c) => ({ k: h.k + (c['k'] as number) }))).toEqual({ k: 7 })
  })

  it('refuses options that are not an object of names and values', () => {
    for (const bad of [null, 3, 'k', [1, 2]]) expect(() => estimatorOptions('demo', { k: 3 }, bad)).toThrow(/demo/)
  })

  it('is what every base applies in with', () => {
    expect(() => kMeans().with(3 as never)).toThrow(/object of names and values/)
    expect(() => standardScaler().with([] as never)).toThrow(/object of names and values/)
  })
})

describe('estimatorFactory', () => {
  it('gives the prototype with nothing, and its with otherwise', () => {
    expect(kMeans()).toBe(kMeans())
    expect(kMeans({ nClusters: 5 }).hyper.nClusters).toBe(5)
    expect(kMeans.with({ nClusters: 5 }).hyper).toEqual(kMeans({ nClusters: 5 }).hyper)
    expect(() => kMeans(3 as never)).toThrow(/object of names and values/)
  })

  it('keeps withObservables of the defaults on the factory', () => {
    const made = estimatorFactory(kMeans())
    expect(typeof made.withObservables).toBe('function')
  })
})
