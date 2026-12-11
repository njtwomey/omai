import { describe, expect, it } from 'vitest'
import { maskTokens, xy } from '../../data/index.ts'
import { crossEntropy } from '../../losses/index.ts'
import { adam } from '../../optim/index.ts'
import { foldIn, key } from '../../random/index.ts'
import { cast, item, reshape, take, tensor, toFlat, type Value, zeros } from '../../tensor/index.ts'
import { TransformerLM } from '../blocks/transformer.ts'
import type { Module, Params } from '../module/module.ts'
import { type FitObjective, fit, type ObjectiveScope } from './fit.ts'
import { fillMask, maskedLanguageModelling } from './masked-lm.ts'

const ids = tensor([
  [0, 1, 2, 3, 4, 0, 1, 2],
  [2, 3, 4, 0, 1, 2, 3, 4],
])
const V = 6
const MASK = 5

/** A scope whose model is a fixed table: the logits of an id are its row of the table. */
const tableScope = (table: Value, k = key(0)): ObjectiveScope => ({
  apply: (_p, x) => take2(table, x),
  key: k,
  step: 0,
  train: true,
})
const take2 = (table: Value, x: Value): Value =>
  reshape(take(table, cast(reshape(x, [-1]), 'int32'), 0), [...x.shape, V])

describe('maskedLanguageModelling', () => {
  const objective: FitObjective = maskedLanguageModelling({ maskId: MASK, vocabulary: 5 })
  const data = xy(ids, ids)

  it('is ln V for a model that knows nothing, whatever the mask', () => {
    for (const seed of [0, 1, 2]) {
      const scope: ObjectiveScope = {
        apply: (_p, x) => zeros([...x.shape, V]),
        key: key(seed),
        step: seed,
        train: true,
      }
      expect(item(objective({}, data, scope))).toBeCloseTo(Math.log(V), 12)
    }
  })

  it('averages the cross-entropy over the selected positions of the mask its key draws', () => {
    const table = tensor(
      Array.from({ length: V }, (_, i) => Array.from({ length: V }, (_, j) => Math.sin(3 * i + 5 * j))),
    )
    const scope = tableScope(table, key(7))
    const loss = item(objective({}, data, scope))
    // The same mask, the same table, the cross-entropy at the selected positions by hand.
    const masked = maskTokens(ids, { rate: 0.15, maskId: MASK, vocabulary: 5, ignoreIndex: -1 }, foldIn(key(7), 0))
    const logits = take2(table, masked.input as Value)
    const targets = toFlat(masked.targets)
    const flat = toFlat(logits)
    let total = 0
    let count = 0
    targets.forEach((t, i) => {
      if (t < 0) return
      const row = flat.slice(i * V, (i + 1) * V)
      const lse = Math.log(row.reduce((s, v) => s + Math.exp(v), 0))
      total += lse - (row[t] as number)
      count++
    })
    expect(count).toBeGreaterThanOrEqual(2)
    expect(loss).toBeCloseTo(total / count, 12)
    expect(loss).toBeCloseTo(item(crossEntropy(logits, masked.targets, { ignoreIndex: -1 })), 12)
  })

  it('draws a different mask at a different key and the same mask at the same key', () => {
    const table = tensor(Array.from({ length: V }, (_, i) => Array.from({ length: V }, (_, j) => Math.cos(2 * i + j))))
    const at = (seed: number): number => item(objective({}, data, tableScope(table, key(seed))))
    expect(at(3)).toBe(at(3))
    expect(new Set([0, 1, 2, 3, 4, 5].map(at)).size).toBeGreaterThan(3)
  })

  it('reads the logits of a record, as a transformer language model returns them', () => {
    const scope: ObjectiveScope = {
      apply: (_p, x) => ({ output: zeros([...x.shape, V]) }) as unknown as Value,
      key: key(0),
      step: 0,
      train: true,
    }
    expect(item(objective({}, data, scope))).toBeCloseTo(Math.log(V), 12)
  })
})

describe('fillMask', () => {
  const row = [0.2, 0.1, 0.6, 0.1].map(Math.log)
  const constant = { params: {}, apply: () => tensor([[row, row, row]]) }

  it('lists the most probable tokens with their probabilities, never the mask id', () => {
    const r = fillMask(constant, [0, 1, 3], [1], { maskId: 3, k: 2 })
    expect(r.tokens).toEqual([[2, 0]])
    expect(r.probs[0]?.[0]).toBeCloseTo(0.6, 12)
    expect(r.probs[0]?.[1]).toBeCloseTo(0.2, 12)
    // Allowing the mask id back lets it rank by its probability.
    expect(fillMask(constant, [0, 1, 3], [1], { maskId: 3, k: 4, exclude: [] }).tokens[0]).toEqual([2, 0, 1, 3])
  })

  it('hides every given position at once, and hands the model the ids with the mask id in them', () => {
    let seen: number[] = []
    const spy = {
      params: {},
      apply: (_p: Params, x: Value): Value => {
        seen = Array.from(toFlat(x))
        return tensor([[row, row, row, row]])
      },
    }
    const r = fillMask(spy, [0, 1, 2, 0], [0, 3], { maskId: 9 })
    expect(seen).toEqual([9, 1, 2, 9])
    expect(r.positions).toEqual([0, 3])
    expect(r.tokens).toHaveLength(2)
  })

  it('refuses ids that are not a vector and positions outside the sequence', () => {
    expect(() => fillMask(constant, [[0, 1]], [0], { maskId: 3 })).toThrow(/vector/)
    expect(() => fillMask(constant, [0, 1, 3], [3], { maskId: 3 })).toThrow(/outside/)
  })
})

describe('fit with the objective', () => {
  it('learns to fill in a periodic sequence from both sides, and fillMask reads it', () => {
    const rows = tensor(Array.from({ length: 5 }, (_, s) => Array.from({ length: 8 }, (_, j) => (s + j) % 5)))
    const lm = new TransformerLM(V, 16, 1, 2, {
      causal: false,
      rope: 10,
      gated: false,
      hidden: 32,
      tieEmbeddings: false,
      key: key(0),
    })
    const result = fit(lm as unknown as Module, xy(rows, rows), {
      objective: maskedLanguageModelling({ maskId: MASK, vocabulary: 5 }),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 100,
      batchSize: 5,
      key: key(1),
    })
    const mean = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0) / v.length
    // The start is about ln 6 = 1.79 (an untrained model); the masked tokens are determined by their neighbours.
    expect(mean(result.losses.slice(0, 5))).toBeGreaterThan(1.2)
    expect(mean(result.losses.slice(-10))).toBeLessThan(0.6 * mean(result.losses.slice(0, 5)))
    // Hide the 1 between 0 and 2 and the 3 between 2 and 4 of 3 4 0 1 2 3 4 0.
    const filled = fillMask(lm, [3, 4, 0, 1, 2, 3, 4, 0], [3, 5], { maskId: MASK, k: 2 })
    expect(filled.tokens[0]?.[0]).toBe(1)
    expect(filled.tokens[1]).toContain(3)
    expect(filled.probs[0]?.[0]).toBeGreaterThan(filled.probs[0]?.[1] ?? 1)
  })
})
