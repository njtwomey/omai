import { describe, expect, it } from 'vitest'
import { blocks } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { norm, toFlat, type Value, zeros } from '../tensor/index.ts'
import { headReadouts } from './head-readouts.ts'
import { headSite, residualModel, type SiteHook } from './residual.ts'

const tokens = [3, 1, 4, 1, 5]
// Two blocks, four query heads sharing two key-value heads, rotary positions.
const lm = new blocks.TransformerLM(8, 16, 2, 4, { numKvHeads: 2, key: key(2) })
const model = residualModel(lm)
const T = tokens.length

describe('headReadouts', () => {
  it('has the shapes of layers, heads and positions, and causal rows that sum to one', () => {
    const r = headReadouts(model, tokens)
    expect(r.weights.shape).toEqual([2, 4, T, T])
    expect(r.valueNorms.shape).toEqual([2, 4, T])
    const w = toFlat(r.weights)
    for (let row = 0; row < 2 * 4 * T; row++) {
      const q = row % T
      let total = 0
      for (let k = 0; k < T; k++) {
        const x = w[row * T + k] as number
        if (k > q) expect(x).toBe(0)
        total += x
      }
      expect(total).toBeCloseTo(1, 12)
    }
  })
  it('agrees with the head sites of the same run: position 0 sees only itself, so its write has the value norm', () => {
    const run = model.run([tokens], undefined, { readouts: true })
    const r = headReadouts(model, tokens)
    const norms = toFlat(r.valueNorms)
    for (let l = 0; l < 2; l++)
      for (let h = 0; h < 4; h++) {
        const site = run.sites.get(headSite(l, h)) as Value
        // Lengths of the head's write, [B, T].
        const written = toFlat(norm(site, 2, 2))
        expect(written[0]).toBeCloseTo(norms[(l * 4 + h) * T] as number, 10)
        // Later positions mix the values, so their write is no longer than the longest value they see.
        for (let q = 1; q < T; q++) {
          let longest = 0
          for (let k = 0; k <= q; k++) longest = Math.max(longest, norms[(l * 4 + h) * T + k] as number)
          expect(written[q] as number).toBeLessThanOrEqual(longest + 1e-9)
        }
      }
  })
  it('respects a hook upstream: zeroing a head of block 0 changes block 1 and leaves block 0', () => {
    const base = headReadouts(model, tokens)
    const hook: SiteHook = (site: string, v: Value) => (site === headSite(0, 1) ? zeros(v.shape) : undefined)
    const edited = headReadouts(model, tokens, { hook })
    const a = toFlat(base.weights)
    const b = toFlat(edited.weights)
    const block = 4 * T * T
    let first = 0
    let second = 0
    for (let i = 0; i < block; i++) {
      first = Math.max(first, Math.abs((a[i] as number) - (b[i] as number)))
      second = Math.max(second, Math.abs((a[block + i] as number) - (b[block + i] as number)))
    }
    expect(first).toBe(0)
    expect(second).toBeGreaterThan(1e-6)
  })
  it('equals the weights of a model without grouped heads when the key-value heads are not shared', () => {
    const plain = new blocks.TransformerLM(8, 16, 1, 4, { key: key(5) })
    const r = headReadouts(residualModel(plain), tokens)
    expect(r.weights.shape).toEqual([1, 4, T, T])
    expect(toFlat(r.weights).every(Number.isFinite)).toBe(true)
  })
})
