import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { mul, softmax, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { extendedVocabulary, pointerGeneratorMixture } from './pointer-generator.ts'

const near = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number): void => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) expect(Math.abs((a[i] as number) - (b[i] as number))).toBeLessThan(tol)
}

describe('extendedVocabulary', () => {
  it('appends the source-only words in order of first appearance and numbers the source tokens', () => {
    const e = extendedVocabulary(['the', 'cat', 'sat', 'on'], ['the', 'zorp', 'sat', 'zorp', 'blick', 'the'])
    expect(e.words).toEqual(['the', 'cat', 'sat', 'on', 'zorp', 'blick'])
    expect(toFlat(e.sourceIds)).toEqual([0, 4, 2, 4, 5, 0])
    expect(e.extra).toBe(2)
    expect(e.sourceIds.dtype).toBe('int32')
  })

  it('adds nothing when the source is inside the vocabulary, and handles an empty source', () => {
    const inside = extendedVocabulary(['a', 'b'], ['b', 'a', 'b'])
    expect(inside.words).toEqual(['a', 'b'])
    expect(toFlat(inside.sourceIds)).toEqual([1, 0, 1])
    expect(inside.extra).toBe(0)
    const empty = extendedVocabulary(['a'], [])
    expect(empty.sourceIds.shape).toEqual([0])
  })
})

describe('pointerGeneratorMixture', () => {
  // Vocabulary of 5, a source of 4 tokens with two source-only words (ids 5, 6) and a repeated word (id 2).
  const [V, extra] = [5, 2]
  const pVocab = softmax(normal(key(1), [V]))
  const attention = softmax(normal(key(2), [4]))
  const ids = [2, 5, 2, 6]

  it('is pGen Pvocab plus (1 - pGen) times the attention added into the ids, as written out', () => {
    const pGen = 0.3
    const got = toFlat(pointerGeneratorMixture(pVocab, attention, ids, pGen, extra))
    const pv = toFlat(pVocab)
    const at = toFlat(attention)
    const want: number[] = []
    for (let w = 0; w < V + extra; w++) {
      let copy = 0
      ids.forEach((id, i) => {
        if (id === w) copy += at[i] as number
      })
      want.push(pGen * (w < V ? (pv[w] as number) : 0) + (1 - pGen) * copy)
    }
    near(got, want, 1e-15)
    expect(Math.abs(got.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-14)
    // A word the source repeats collects the attention of both its positions.
    expect(got[2]).toBeGreaterThan(pGen * (pv[2] as number) + (1 - pGen) * (at[0] as number) - 1e-15)
  })

  it('generates only when the gate is 1 and copies only when it is 0', () => {
    near(toFlat(pointerGeneratorMixture(pVocab, attention, ids, 1, extra)), [...toFlat(pVocab), 0, 0], 1e-15)
    const copy = toFlat(pointerGeneratorMixture(pVocab, attention, ids, 0, extra))
    expect(copy.slice(0, 2)).toEqual([0, 0])
    near(copy.slice(5), [toFlat(attention)[1] as number, toFlat(attention)[3] as number], 1e-15)
  })

  it('takes batches, with source ids per row or shared, and a gate per row', () => {
    const pv = softmax(normal(key(3), [2, V]))
    const at = softmax(normal(key(4), [2, 4]))
    const perRow = tensor([ids, [0, 1, 6, 6]], { dtype: 'int32' })
    const gate = tensor([[0.2], [0.9]])
    const together = pointerGeneratorMixture(pv, at, perRow, gate, extra)
    expect(together.shape).toEqual([2, V + extra])
    const row1 = pointerGeneratorMixture(toFlat(pv).slice(V), toFlat(at).slice(4), [0, 1, 6, 6], 0.9, extra)
    near(toFlat(together).slice(V + extra), toFlat(row1), 1e-15)
    const shared = pointerGeneratorMixture(pv, at, ids, 0.5, extra)
    near(
      toFlat(shared).slice(0, V + extra),
      toFlat(pointerGeneratorMixture(toFlat(pv).slice(0, V), toFlat(at).slice(0, 4), ids, 0.5, extra)),
      1e-15,
    )
  })

  it('has the gradients of its closed form in the distribution, the attention and the gate', () => {
    const weight = normal(key(5), [V + extra])
    const w = toFlat(weight)
    const loss = (p: { pv: Value; at: Value; gate: Value }): Value =>
      sum(mul(weight, pointerGeneratorMixture(p.pv, p.at, ids, p.gate, extra)))
    const gate = 0.4
    const g = grad(loss)({ pv: pVocab, at: attention, gate: tensor(gate) })
    near(
      toFlat(g.pv),
      w.slice(0, V).map((x) => gate * x),
      1e-14,
    )
    near(
      toFlat(g.at),
      ids.map((id) => (1 - gate) * (w[id] as number)),
      1e-14,
    )
    const pv = toFlat(pVocab)
    const at = toFlat(attention)
    let wantGate = 0
    for (let i = 0; i < V; i++) wantGate += (w[i] as number) * (pv[i] as number)
    ids.forEach((id, i) => {
      wantGate -= (w[id] as number) * (at[i] as number)
    })
    expect(Math.abs((toFlat(g.gate)[0] as number) - wantGate)).toBeLessThan(1e-14)
  })

  it('refuses ids it cannot place and shapes that do not match', () => {
    expect(() => pointerGeneratorMixture(pVocab, attention, [2, 5, 2, 7], 0.5, extra)).toThrow(/source id 7 is outside/)
    expect(() => pointerGeneratorMixture(pVocab, attention, [2, -1, 2, 6], 0.5, extra)).toThrow(
      /source id -1 is outside/,
    )
    expect(() => pointerGeneratorMixture(pVocab, attention, [2, 5, 2], 0.5, extra)).toThrow(
      /do not match the attention/,
    )
    expect(() => pointerGeneratorMixture(pVocab, attention, ids, 0.5, -1)).toThrow(/non-negative integer/)
    expect(() => pointerGeneratorMixture(pVocab, attention, ids, 0.5, 1.5)).toThrow(/non-negative integer/)
  })
})
