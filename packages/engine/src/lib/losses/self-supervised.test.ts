import { describe, expect, it } from 'vitest'
import { expectConformant } from '../../testing/check.ts'
import { valueAndGrad } from '../autodiff/index.ts'
import { key, permutation } from '../random/index.ts'
import {
  add,
  item,
  logSoftmax,
  matmul,
  mul,
  neg,
  reshape,
  sliceAxis,
  softmax,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { binaryCrossEntropyWithLogits } from './classification.ts'
import { dgiLoss, selfDistillationLoss, updateCentre } from './index.ts'

const student = tensor([
  [0.3, -1.2, 2],
  [0.5, 0.15, -0.7],
  [1.1, 0.4, 0.2],
  [-0.6, 0.9, 0.3],
])
const teacher = tensor([
  [0.2, -1, 1.5],
  [0.9, 0.1, -0.2],
  [1, -0.3, 0.6],
  [-0.2, 1.4, -0.5],
])
const centre = tensor([0.4, 0.1, -0.3])

/** The cross-entropy from the centred, sharpened teacher to the student, written out row by row. */
function reference(s: number[][], t: number[][], c: number[], tauS: number, tauT: number): number {
  const softmaxRow = (row: number[], tau: number): number[] => {
    const e = row.map((v) => Math.exp(v / tau))
    const z = e.reduce((a, b) => a + b, 0)
    return e.map((v) => v / z)
  }
  const losses = s.map((row, i) => {
    const p = softmaxRow(
      (t[i] ?? []).map((v, k) => v - (c[k] ?? 0)),
      tauT,
    )
    const q = softmaxRow(row, tauS)
    return -p.reduce((acc, pk, k) => acc + pk * Math.log(q[k] ?? 1), 0)
  })
  return losses.reduce((a, b) => a + b, 0) / losses.length
}

describe('selfDistillationLoss', () => {
  it('matches the written-out centred, sharpened cross-entropy', () => {
    const loss = selfDistillationLoss(student, teacher, { studentTemperature: 0.5, teacherTemperature: 0.2, centre })
    const expected = reference(
      toArray(student) as number[][],
      toArray(teacher) as number[][],
      toArray(centre) as number[],
      0.5,
      0.2,
    )
    expect(item(loss)).toBeCloseTo(expected, 12)
  })

  it('is ln K when the centre cancels the teacher and the student is uniform', () => {
    // The target is uniform whatever the temperatures, and a uniform student gives ln 3 for every target.
    const rows = tensor([
      [1, 2, 3],
      [1, 2, 3],
    ])
    const loss = selfDistillationLoss(zeros([2, 3]), rows, { centre: tensor([1, 2, 3]), teacherTemperature: 0.01 })
    expect(item(loss)).toBeCloseTo(Math.log(3), 12)
  })

  it("sharpens towards the teacher's largest output as its temperature falls", () => {
    const loss = selfDistillationLoss(student, teacher, { studentTemperature: 1, teacherTemperature: 1e-4 })
    const logq = toArray(logSoftmax(student, -1)) as number[][]
    const picks = [2, 0, 0, 1]
    const expected = picks.reduce((s, k, i) => s - (logq[i]?.[k] ?? 0), 0) / picks.length
    expect(item(loss)).toBeCloseTo(expected, 8)
  })

  it('stops the gradient at the teacher and checks against finite differences at the student', () => {
    const { grad } = valueAndGrad((t: Value) => selfDistillationLoss(student, t, { centre }))(teacher)
    expect(Math.max(...(toFlat(grad as Value) as number[]).map(Math.abs))).toBe(0)
    expectConformant(
      (s) => selfDistillationLoss(s, teacher, { studentTemperature: 0.5, teacherTemperature: 0.2, centre }),
      [student],
    )
  })

  it('pairs every student crop with every teacher crop but its own in the multi-crop form', () => {
    const crops = tensor([
      [
        [0.3, -1.2, 2],
        [0.5, 0.15, -0.7],
      ],
      [
        [1.1, 0.4, 0.2],
        [-0.6, 0.9, 0.3],
      ],
      [
        [0.1, 0.2, -0.4],
        [0.8, -0.5, 0.6],
      ],
    ])
    const views = tensor([
      [
        [0.2, -1, 1.5],
        [0.9, 0.1, -0.2],
      ],
      [
        [1, -0.3, 0.6],
        [-0.2, 1.4, -0.5],
      ],
    ])
    const options = { studentTemperature: 0.5, teacherTemperature: 0.2, centre }
    const slice = (x: Value, i: number): Value => reshape(sliceAxis(x, 0, i, i + 1), [2, 3])
    let total = 0
    let pairs = 0
    for (let t = 0; t < 2; t++)
      for (let s = 0; s < 3; s++) {
        if (s === t) continue
        total += item(selfDistillationLoss(slice(crops, s), slice(views, t), options))
        pairs++
      }
    expect(pairs).toBe(4)
    expect(item(selfDistillationLoss(crops, views, { ...options, multiCrop: true }))).toBeCloseTo(total / pairs, 12)
  })

  it('rejects shapes and temperatures it cannot use', () => {
    expect(() => selfDistillationLoss(student, reshape(tensor([[1, 2, 3]]), [3, 1]))).toThrow(/shape|logits/)
    expect(() => selfDistillationLoss(student, teacher, { teacherTemperature: 0 })).toThrow(/positive/)
    expect(() => selfDistillationLoss(student, teacher, { multiCrop: true })).toThrow(/crops/)
  })
})

describe('updateCentre', () => {
  it('moves the centre towards the batch mean of the teacher logits', () => {
    expect(
      toArray(
        updateCentre(
          [0, 0],
          [
            [2, 4],
            [4, 8],
          ],
          0.5,
        ),
      ),
    ).toEqual([1.5, 3])
    expect(toArray(updateCentre([1, 2, 3], teacher, 1))).toEqual([1, 2, 3])
    const mean = toArray(updateCentre([9, 9, 9], teacher, 0)) as number[]
    expect(mean[0]).toBeCloseTo((0.2 + 0.9 + 1 - 0.2) / 4, 14)
  })

  it('averages over leading crop axes as well as the batch', () => {
    const crops = tensor([[[1, 2]], [[3, 6]]])
    expect(toArray(updateCentre([0, 0], crops, 0))).toEqual([2, 4])
  })
})

describe('dgiLoss', () => {
  const features = tensor([[1], [2], [3], [4], [5]])
  const edges = tensor(
    [
      [0, 1],
      [1, 2],
    ],
    { dtype: 'int32' },
  )
  const identity = (x: Value): Value => x

  it('scores the real embeddings against 1 and the row-shuffled ones against 0', () => {
    const k = key(7)
    // The weights depend on the row, so the order of the shuffled features matters (a plain mean would not see it).
    const weights = tensor([[1], [-2], [3], [-1], [2]])
    const loss = dgiLoss(identity, features, edges, (h) => mul(h, weights), k)
    const shuffled = take(features, permutation(k, 5), 0)
    const expected =
      item(binaryCrossEntropyWithLogits(mul(features, weights), tensor([[1], [1], [1], [1], [1]]))) +
      item(binaryCrossEntropyWithLogits(mul(shuffled, weights), zeros([5, 1])))
    expect(item(loss)).toBeCloseTo(expected, 14)
  })

  it('is two terms of ln 2 for a discriminator that scores everything 0', () => {
    const loss = dgiLoss(identity, features, edges, (h) => mul(h, 0), key(1))
    expect(item(loss)).toBeCloseTo(2 * Math.LN2, 14)
  })

  it('hands the discriminator the sigmoid of the mean embedding as the summary, broadcast to every node', () => {
    const seen: number[][] = []
    dgiLoss(
      identity,
      features,
      edges,
      (h, s) => {
        seen.push(toFlat(s) as number[])
        return mul(h, 0)
      },
      key(1),
    )
    const expected = 1 / (1 + Math.exp(-3))
    for (const s of seen) for (const v of s) expect(v).toBeCloseTo(expected, 14)
    expect(seen[0]?.length).toBe(5)
  })

  it('takes a readout and a key: another key shuffles differently', () => {
    const weights = tensor([[1], [-2], [3], [-1], [2]])
    const f = (k: number): number => item(dgiLoss(identity, features, edges, (h) => mul(h, weights), key(k)))
    const values = new Set([0, 1, 2, 3, 4, 5].map(f))
    expect(values.size).toBeGreaterThan(1)
    const loss = dgiLoss(identity, features, edges, (h, s) => mul(h, s), key(2), {
      readout: (h) => add(mul(sum(h, 0, true), 0), 1),
    })
    expect(Number.isFinite(item(loss))).toBe(true)
  })

  it('checks against finite differences through an encoder and a discriminator', () => {
    const x = tensor([
      [0.3, -1.2],
      [0.5, 0.15],
      [1.1, 0.4],
      [-0.6, 0.9],
    ])
    const w = tensor([
      [0.5, -0.3, 0.2],
      [0.1, 0.4, -0.6],
    ])
    const v = tensor([[0.7], [-0.2], [0.5]])
    expectConformant(
      (weights, head) =>
        dgiLoss(
          (z) => matmul(z, weights),
          x,
          edges,
          (h, s) => matmul(add(h, neg(mul(s, 0.5))), head),
          key(3),
        ),
      [w, v],
    )
    expect(softmax(w, -1).shape).toEqual([2, 3])
  })
})
