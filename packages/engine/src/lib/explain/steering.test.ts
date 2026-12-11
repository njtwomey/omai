import { describe, expect, it } from 'vitest'
import { blocks } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { argmax, norm, toFlat, type Value } from '../tensor/index.ts'
import { plantedCopyCircuit } from './planted.ts'
import { residualModel } from './residual.ts'
import { ablateDirection, composeHooks, steer, steeringVector } from './steering.ts'

// The planted copier has one-hot embeddings over six tokens, so the stream at 'embed' is the token's coordinate vector.
const copier = residualModel(plantedCopyCircuit().lm)
const embedOf = (tokens: number[], hook?: Parameters<typeof copier.run>[1]): number[][] => {
  const flat = toFlat(copier.run([tokens], hook).sites.get('embed') as Value)
  return tokens.map((_, p) => Array.from(flat.slice(p * 6, (p + 1) * 6)))
}

describe('steeringVector', () => {
  it('is the difference of the group means at the site and position', () => {
    // Last tokens 0 and 2 against 1 and 1: mean (e0 + e2) / 2 minus e1.
    const v = steeringVector(
      copier,
      [
        [4, 0],
        [5, 2],
      ],
      [
        [3, 1],
        [4, 1],
      ],
      { site: 'embed' },
    )
    expect(Array.from(toFlat(v))).toEqual([0.5, -1, 0.5, 0, 0, 0])
    // Position 0 reads the first tokens instead.
    const first = steeringVector(copier, [[4, 0]], [[3, 1]], { site: 'embed', position: 0 })
    expect(Array.from(toFlat(first))).toEqual([0, 0, 0, -1, 1, 0])
  })
  it('refuses unknown sites, bad positions and empty groups', () => {
    expect(() => steeringVector(copier, [[1]], [[2]], { site: 'nowhere' })).toThrow(/unknown site/)
    expect(() => steeringVector(copier, [[1]], [[2]], { site: 'embed', position: 4 })).toThrow(/position/)
    expect(() => steeringVector(copier, [], [[2]], { site: 'embed' })).toThrow(/at least one/)
  })
})

describe('steer', () => {
  it('adds the scaled vector at the chosen positions only', () => {
    const v = [0, 0, 1, 0, 0, 0]
    const base = embedOf([3, 0, 1])
    const last = embedOf([3, 0, 1], steer(v, { site: 'embed', scale: 2.5, positions: 'last' }))
    const all = embedOf([3, 0, 1], steer(v, { site: 'embed', scale: 2.5 }))
    const some = embedOf([3, 0, 1], steer(v, { site: 'embed', scale: 2.5, positions: [0, -1] }))
    for (let p = 0; p < 3; p++)
      for (let j = 0; j < 6; j++) {
        const extra = j === 2 ? 2.5 : 0
        expect(last[p]?.[j]).toBe((base[p]?.[j] as number) + (p === 2 ? extra : 0))
        expect(all[p]?.[j]).toBe((base[p]?.[j] as number) + extra)
        expect(some[p]?.[j]).toBe((base[p]?.[j] as number) + (p === 1 ? 0 : extra))
      }
  })
  it('moves the prediction towards the steered token and leaves other sites alone', () => {
    const prompt = [[3, 4]]
    const argmaxLast = (hook?: Parameters<typeof copier.run>[1]): number => {
      const logits = copier.run(prompt, hook).logits
      return toFlat(argmax(logits, -1))[1] as number
    }
    const natural = argmaxLast()
    expect(natural).not.toBe(0)
    // A large push along the embedding coordinate of token 0 makes it the prediction.
    expect(argmaxLast(steer([1, 0, 0, 0, 0, 0], { site: 'embed', scale: 10, positions: 'last' }))).toBe(0)
    // A hook at another site does not touch the embedding.
    expect(embedOf([3, 4], steer([1, 0, 0, 0, 0, 0], { site: 'layer0.mlp', scale: 10 }))).toEqual(embedOf([3, 4]))
  })
})

describe('ablateDirection', () => {
  it('removes the component along the direction, whatever its length, and is idempotent', () => {
    const d = [3, 0, 4, 0, 0, 0]
    const once = embedOf([2, 5], ablateDirection(d))
    // Token 2 is e2 = (0, 0, 1, ...): its component along (0.6, 0, 0.8) is 0.8, leaving (-0.48, 0, 0.36).
    expect(once[0]?.[0]).toBeCloseTo(-0.48, 12)
    expect(once[0]?.[2]).toBeCloseTo(0.36, 12)
    // Token 5 is orthogonal to the direction and unchanged.
    expect(once[1]).toEqual([0, 0, 0, 0, 0, 1])
    const along = once.map((row) => (row[0] as number) * 0.6 + (row[2] as number) * 0.8)
    for (const a of along) expect(Math.abs(a)).toBeLessThan(1e-12)
    const twice = embedOf([2, 5], composeHooks(ablateDirection(d), ablateDirection([6, 0, 8, 0, 0, 0])))
    for (let p = 0; p < twice.length; p++)
      for (let j = 0; j < 6; j++) expect(twice[p]?.[j]).toBeCloseTo(once[p]?.[j] as number, 12)
  })
  it('acts on the writes of every component by default and on chosen sites when asked', () => {
    const lm = new blocks.TransformerLM(7, 8, 2, 2, { key: key(4) })
    const m = residualModel(lm)
    const d = [1, 0, 0, 0, 0, 0, 0, 0]
    const out = m.run([[1, 2, 3]], ablateDirection(d))
    for (const site of ['embed', 'layer0.attn', 'layer1.mlp']) {
      const flat = toFlat(out.sites.get(site) as Value)
      for (let p = 0; p < 3; p++) expect(Math.abs(flat[p * 8] as number)).toBeLessThan(1e-12)
    }
    const only = m.run([[1, 2, 3]], ablateDirection(d, { sites: ['layer0.mlp'] }))
    expect(Math.abs(toFlat(only.sites.get('layer0.mlp') as Value)[0] as number)).toBeLessThan(1e-12)
    // The embeddings were not touched.
    const plain = m.run([[1, 2, 3]])
    expect(toFlat(only.sites.get('embed') as Value)).toEqual(toFlat(plain.sites.get('embed') as Value))
    expect(norm(out.logits, 2, 2).shape).toEqual([1, 3])
    expect(() => ablateDirection([0, 0, 0])).toThrow(/zero/)
  })
})
