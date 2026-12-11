import { describe, expect, it } from 'vitest'
import { argmax, toFlat, type Value, zeros } from '../tensor/index.ts'
import { headReadouts } from './head-readouts.ts'
import { plantedInductionCircuit } from './planted-induction.ts'
import type { SiteHook } from './residual.ts'

const { lm, model, truth } = plantedInductionCircuit()
const A = 0
const B = 1
const C = 2
const D = 3
// BOS, then A B C D, then A B C again.
const prompt = [truth.bos, A, B, C, D, A, B, C]
const T = prompt.length
const predictions = (hook?: SiteHook): number[] => Array.from(toFlat(argmax(model.run([prompt], hook).logits, -1)))
const knock =
  (layer: number, head: number): SiteHook =>
  (site: string, v: Value) =>
    site === `layer${layer}.head${head}` ? zeros(v.shape) : undefined

describe('plantedInductionCircuit', () => {
  it('completes the repeated sequence: after A B C the next tokens are D, then the rest it has seen', () => {
    const p = predictions()
    // Positions 5, 6, 7 hold A, B, C: the copies of positions 1, 2, 3 are followed by B, C, D.
    expect(p.slice(5)).toEqual([B, C, D])
  })
  it('has a previous-token head in block 0 and an induction head in block 1', () => {
    const r = headReadouts(model, prompt)
    const w = (l: number, h: number, q: number, k: number): number =>
      toFlat(r.weights)[((l * 2 + h) * T + q) * T + k] as number
    for (let q = 2; q < T; q++) expect(w(0, 0, q, q - 1)).toBeGreaterThan(0.9)
    // The induction head at the second A, B, C looks at the token after the earlier copy.
    expect(w(1, 0, 5, 2)).toBeGreaterThan(0.9)
    expect(w(1, 0, 6, 3)).toBeGreaterThan(0.9)
    expect(w(1, 0, 7, 4)).toBeGreaterThan(0.9)
  })
  it('breaks when either head of the circuit is knocked out and ignores the other heads', () => {
    const base = predictions()
    expect(predictions(knock(1, 0)).slice(5)).not.toEqual(base.slice(5))
    expect(predictions(knock(0, 0)).slice(5)).not.toEqual(base.slice(5))
    expect(predictions(knock(0, 1))).toEqual(base)
    expect(predictions(knock(1, 1))).toEqual(base)
    const full = toFlat(model.run([prompt]).logits)
    const other = toFlat(model.run([prompt], knock(1, 1)).logits)
    for (let i = 0; i < full.length; i++) expect(other[i]).toBeCloseTo(full[i] as number, 12)
  })
  it('looks at the beginning-of-sequence token when nothing matches, and writes nothing', () => {
    const distinct = [truth.bos, A, B, C, D]
    const r = headReadouts(model, distinct)
    const w = toFlat(r.weights)
    // Block 1, head 0, query at the last position: no earlier copy of D, so it sinks into position 0.
    expect(w[((1 * 2 + 0) * 5 + 4) * 5 + 0] as number).toBeGreaterThan(0.5)
    const logits = toFlat(model.run([distinct]).logits)
    const V = truth.vocab + 1
    // Ordinary-token logits at the last position are all equal (the output subspace is empty there).
    const last = Array.from(logits.slice(4 * V, 4 * V + truth.vocab))
    expect(Math.max(...last) - Math.min(...last)).toBeLessThan(0.1)
  })
  it('takes other vocabularies and widths and refuses ones the subspaces do not fit', () => {
    const wide = plantedInductionCircuit({ vocab: 12, dim: 48 })
    const p = [12, 0, 1, 2, 11, 0, 1, 2]
    const got = Array.from(toFlat(argmax(wide.model.run([p]).logits, -1)))
    expect(got.slice(5)).toEqual([1, 2, 11])
    expect(() => plantedInductionCircuit({ vocab: 8, dim: 16 })).toThrow(/dim/)
    expect(() => plantedInductionCircuit({ vocab: 8, dim: 28 })).toThrow(/pairs/)
    expect(lm.vocabSize).toBe(9)
  })
})
