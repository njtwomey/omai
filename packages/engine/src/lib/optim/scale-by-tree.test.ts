import { describe, expect, it } from 'vitest'
import { tensor, toArray, type Value } from '../tensor/index.ts'
import { chain, multiTransform, scaleByLearningRate, scaleByTree } from './transform.ts'

describe('scaleByTree', () => {
  it('multiplies each leaf of the updates by its number, in a nested tree', () => {
    const g = { layers: [{ w: tensor([2, 4]) }, { w: tensor([1]) }], b: tensor([3]) }
    const t = scaleByTree({ layers: [{ w: 0.5 }, { w: 3 }], b: -1 })
    const u = t.update(g, t.init(g)).updates as { layers: { w: Value }[]; b: Value }
    expect(toArray(u.layers[0]?.w as Value)).toEqual([1, 2])
    expect(toArray(u.layers[1]?.w as Value)).toEqual([3])
    expect(toArray(u.b)).toEqual([-3])
  })

  it('takes scalar values as multipliers and chains before the learning rate', () => {
    const g = { w: tensor([2]), b: tensor([2]) }
    const t = chain(scaleByTree({ w: tensor(0.5), b: 2 }), scaleByLearningRate(0.1))
    const u = t.update(g, t.init(g)).updates as { w: Value; b: Value }
    expect(toArray(u.w)).toEqual([-0.1])
    expect(toArray(u.b)).toEqual([-0.4])
  })

  it('works inside a group of multiTransform, where its leaves arrive as an array', () => {
    const g = { w: tensor([2]), b: tensor([2]) }
    const t = multiTransform({ scaled: scaleByTree([3]), plain: scaleByLearningRate(1) }, { w: 'scaled', b: 'plain' })
    const u = t.update(g, t.init(g), g).updates as { w: Value; b: Value }
    expect(toArray(u.w)).toEqual([6])
    expect(toArray(u.b)).toEqual([-2])
  })

  it('refuses a tree of another number of leaves, and leaves that are not numbers', () => {
    const t = scaleByTree({ w: 1, b: 2 })
    expect(() => t.update({ w: tensor([1]) }, undefined)).toThrow(/multipliers/)
    expect(() => scaleByTree({ w: 'x' })).toThrow(/numbers/)
  })
})
