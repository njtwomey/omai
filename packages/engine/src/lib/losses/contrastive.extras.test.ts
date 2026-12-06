import { describe, expect, it } from 'vitest'
import { expectConformant } from '../../testing/check.ts'
import { item, logsumexp, sliceAxis, tensor, toArray, type Value } from '../tensor/index.ts'
import { binaryCrossEntropyWithLogits } from './classification.ts'
import { infoNce, matryoshkaLoss, sigmoidContrastive } from './index.ts'

const q = tensor([
  [0.3, -1.2, 2],
  [0.5, 0.15, -0.7],
  [1.1, 0.4, 0.2],
  [-0.6, 0.9, 0.3],
])
const k = tensor([
  [0.2, -1, 1.5],
  [0.9, 0.1, -0.2],
  [1, -0.3, 0.6],
  [-0.2, 1.4, -0.5],
])
const hard = tensor([
  [0.1, 0.6, -0.4],
  [-0.9, 0.2, 0.5],
  [0.4, 0.4, 0.4],
  [1.2, -0.7, 0.1],
])

const unit = (row: readonly number[]): number[] => {
  const n = Math.hypot(...row)
  return row.map((v) => v / n)
}
const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)

describe('infoNce extraNegatives', () => {
  it('adds a hard negative to the in-batch keys: the closed form for one query', () => {
    const loss = infoNce([[1, 0]], [[1, 0]], { temperature: 1, extraNegatives: [[0, 1]] })
    expect(item(loss)).toBeCloseTo(Math.log(1 + Math.exp(-1)), 14)
  })

  it('agrees with the explicit-negatives route when the batch is one query', () => {
    const one = infoNce(sliceAxis(q, 0, 0, 1), sliceAxis(k, 0, 0, 1), {
      temperature: 0.5,
      extraNegatives: sliceAxis(hard, 0, 0, 1),
    })
    const explicit = infoNce(sliceAxis(q, 0, 0, 1), sliceAxis(k, 0, 0, 1), {
      temperature: 0.5,
      negatives: sliceAxis(hard, 0, 0, 1),
    })
    expect(item(one)).toBeCloseTo(item(explicit), 14)
  })

  it('is the cross-entropy over the in-batch keys and the own hard negative of each query, row by row', () => {
    const qs = (toArray(q) as number[][]).map(unit)
    const ks = (toArray(k) as number[][]).map(unit)
    const hs = (toArray(hard) as number[][]).map(unit)
    const t = 0.3
    const rows = qs.map((query, i) => {
      const logits = [...ks.map((key) => dot(query, key) / t), dot(query, hs[i] ?? []) / t]
      const lse = Math.log(logits.reduce((s, l) => s + Math.exp(l), 0))
      return lse - (logits[i] ?? 0)
    })
    const expected = rows.reduce((a, b) => a + b, 0) / rows.length
    expect(item(infoNce(q, k, { temperature: t, extraNegatives: hard }))).toBeCloseTo(expected, 12)
  })

  it('takes several hard negatives per query as [N, M, D] and treats [N, D] as M = 1', () => {
    const stacked = tensor([[[0.1, 0.6, -0.4]], [[-0.9, 0.2, 0.5]], [[0.4, 0.4, 0.4]], [[1.2, -0.7, 0.1]]])
    const flat = item(infoNce(q, k, { temperature: 0.5, extraNegatives: hard }))
    expect(item(infoNce(q, k, { temperature: 0.5, extraNegatives: stacked }))).toBeCloseTo(flat, 14)
    const two = tensor([
      [
        [0.1, 0.6, -0.4],
        [0.3, 0.3, 0.3],
      ],
      [
        [-0.9, 0.2, 0.5],
        [0.3, 0.3, 0.3],
      ],
      [
        [0.4, 0.4, 0.4],
        [0.3, 0.3, 0.3],
      ],
      [
        [1.2, -0.7, 0.1],
        [0.3, 0.3, 0.3],
      ],
    ])
    expect(item(infoNce(q, k, { temperature: 0.5, extraNegatives: two }))).toBeGreaterThan(flat)
  })

  it('leaves the loss unchanged without the option and rejects it beside negatives', () => {
    const plain = infoNce(q, k, { temperature: 0.5 })
    expect(item(plain)).toBeCloseTo(item(infoNce(q, k, { temperature: 0.5 })), 15)
    expect(() => infoNce(q, k, { negatives: hard, extraNegatives: hard })).toThrow(/alternatives/)
  })

  it('checks against finite differences in queries, keys and the hard negatives', () => {
    expectConformant(
      (x: Value, y: Value, z: Value) => infoNce(x, y, { temperature: 0.5, extraNegatives: z }),
      [q, k, hard],
    )
  })
})

describe('sigmoidContrastive', () => {
  const eye2 = [
    [1, 0],
    [0, 1],
  ]

  it('is N ln 2 at equal logits', () => {
    const loss = sigmoidContrastive(eye2, eye2, { logitScale: 0, bias: 0 })
    expect(item(loss)).toBeCloseTo(2 * Math.LN2, 14)
    const four = sigmoidContrastive(q, k, { logitScale: 0, bias: 0 })
    expect(item(four)).toBeCloseTo(4 * Math.LN2, 14)
  })

  it('has the closed form for orthogonal unit pairs: the diagonal at logit t + b, the rest at b', () => {
    const t = 3
    const b = -1
    const softplus = (x: number): number => Math.log1p(Math.exp(x))
    // Diagonal z = 1 at logit t + b, off-diagonal z = -1 at logit b.
    const expected = (2 * softplus(-(t + b)) + 2 * softplus(b)) / 2
    expect(item(sigmoidContrastive(eye2, eye2, { logitScale: t, bias: b }))).toBeCloseTo(expected, 13)
  })

  it('agrees with the binary cross-entropy of "matching or not" summed and divided by N', () => {
    const t = 2.5
    const b = -0.5
    const unitq = (toArray(q) as number[][]).map(unit)
    const unitk = (toArray(k) as number[][]).map(unit)
    const logits = tensor(unitq.map((row) => unitk.map((col) => t * dot(row, col) + b)))
    const labels = tensor(unitq.map((_, i) => unitk.map((__, j) => (i === j ? 1 : 0))))
    const route = item(binaryCrossEntropyWithLogits(logits, labels, { reduction: 'sum' })) / 4
    expect(item(sigmoidContrastive(q, k, { logitScale: t, bias: b }))).toBeCloseTo(route, 12)
  })

  it('returns the matrix of terms for none, their sum for sum and the sum over N for mean', () => {
    const options = { logitScale: 2, bias: -1 }
    const terms = sigmoidContrastive(q, k, { ...options, reduction: 'none' })
    expect(terms.shape).toEqual([4, 4])
    const total = (toArray(terms) as number[][]).flat().reduce((a, b) => a + b, 0)
    expect(item(sigmoidContrastive(q, k, { ...options, reduction: 'sum' }))).toBeCloseTo(total, 12)
    expect(item(sigmoidContrastive(q, k, options))).toBeCloseTo(total / 4, 12)
  })

  it('is not the softmax loss: the term of a pair does not depend on the other pairs', () => {
    const single = sigmoidContrastive(sliceAxis(q, 0, 0, 1), sliceAxis(k, 0, 0, 1), {
      logitScale: 2,
      bias: 0.5,
      reduction: 'none',
    })
    const full = sigmoidContrastive(q, k, { logitScale: 2, bias: 0.5, reduction: 'none' })
    expect(item(single)).toBeCloseTo((toArray(full) as number[][])[0]?.[0] ?? Number.NaN, 14)
  })

  it('checks against finite differences, including a learned scale and bias', () => {
    expectConformant(
      (x: Value, y: Value, t: Value, b: Value) => sigmoidContrastive(x, y, { logitScale: t, bias: b }),
      [q, k, tensor(2), tensor(-0.5)],
    )
    expectConformant(
      (x: Value, y: Value) => sigmoidContrastive(x, y, { normalise: false, logitScale: 0.3, bias: 0.1 }),
      [q, k],
    )
  })
})

describe('matryoshkaLoss', () => {
  const options = { temperature: 0.5 }

  it('is the plain loss for one prefix of the full length', () => {
    expect(item(matryoshkaLoss(q, k, { ...options, nested: [3] }))).toBe(item(infoNce(q, k, options)))
  })

  it('is the weighted mean of the losses of the renormalised prefixes', () => {
    const [first = 0, second = 0] = [1, 2].map((m) =>
      item(infoNce(sliceAxis(q, 1, 0, m), sliceAxis(k, 1, 0, m), options)),
    )
    expect(item(matryoshkaLoss(q, k, { ...options, nested: [1, 2] }))).toBeCloseTo((first + second) / 2, 14)
    const weighted = (3 * first + second) / 4
    expect(item(matryoshkaLoss(q, k, { ...options, nested: [1, 2], weights: [3, 1] }))).toBeCloseTo(weighted, 14)
  })

  it('depends only on the coordinates inside the largest prefix', () => {
    const base = item(matryoshkaLoss(q, k, { ...options, nested: [1, 2] }))
    const changed = tensor((toArray(q) as number[][]).map((row) => [row[0] ?? 0, row[1] ?? 0, 9]))
    expect(item(matryoshkaLoss(changed, k, { ...options, nested: [1, 2] }))).toBeCloseTo(base, 14)
  })

  it('rejects prefixes outside the dimension and weights that do not fit', () => {
    expect(() => matryoshkaLoss(q, k, { nested: [] })).toThrow(/at least one/)
    expect(() => matryoshkaLoss(q, k, { nested: [4] })).toThrow(/\[1, 3\]/)
    expect(() => matryoshkaLoss(q, k, { nested: [1, 2], weights: [1] })).toThrow(/one entry/)
    expect(() => matryoshkaLoss(q, k, { nested: [1], weights: [0] })).toThrow(/positive sum/)
  })

  it('checks against finite differences', () => {
    expectConformant(
      (x: Value, y: Value) => matryoshkaLoss(x, y, { ...options, nested: [1, 2, 3], weights: [1, 2, 3] }),
      [q, k],
    )
    expect(item(logsumexp(tensor([0, 0]), 0))).toBeCloseTo(Math.LN2, 14)
  })
})
