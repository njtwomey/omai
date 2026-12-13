import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { item, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { classPrototypes, prototypeDistances, prototypeLogits, prototypicalLoss } from './few-shot.ts'

const flat = (v: unknown): number[] => Array.from(toFlat(v as Value))
const close = (actual: readonly number[], expected: readonly number[], digits = 10): void => {
  expect(actual).toHaveLength(expected.length)
  for (const [i, v] of actual.entries()) expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits)
}

describe('classPrototypes', () => {
  it('is the mean of each class block of the support set', () => {
    expect(
      toArray(
        classPrototypes(
          [
            [0, 0],
            [2, 2],
            [10, 0],
            [10, 4],
            [3, 3],
            [5, 5],
          ],
          3,
          2,
        ),
      ),
    ).toEqual([
      [1, 1],
      [10, 2],
      [4, 4],
    ])
  })

  it('flattens higher-rank embeddings and refuses a wrong support size', () => {
    const support = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    expect(toArray(classPrototypes(support, 2, 1))).toEqual([
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ])
    expect(() => classPrototypes([[0], [1], [2]], 2, 2)).toThrow(/expected 4 support rows/)
  })
})

describe('prototypeDistances', () => {
  it('matches the squared Euclidean and cosine definitions', () => {
    const q = [
      [1, 0],
      [0, 2],
    ]
    const c = [
      [0, 0.5],
      [3, 0],
    ]
    // squared distances: (1, -0.5)^2 = 1.25, (-2, 0)^2 = 4; (0, 1.5)^2 = 2.25, (-3, 2)^2 = 13
    close(flat(prototypeDistances(q, c)), [1.25, 4, 2.25, 13])
    // cosines: q0 . c0 = 0, q0 . c1 = 1; q1 . c0 = 1, q1 . c1 = 0
    close(flat(prototypeDistances(q, c, 'cosine')), [1, 0, 0, 1])
  })

  it('ignores the length of a vector under the cosine distance', () => {
    close(flat(prototypeDistances([[10, 10]], [[0.1, 0.1]], 'cosine')), [0])
  })

  it('puts the zero vector at cosine distance one, with a finite gradient', () => {
    close(
      flat(
        prototypeDistances(
          [[0, 0]],
          [
            [1, 0],
            [0, 0],
          ],
          'cosine',
        ),
      ),
      [1, 1],
    )
    const slope = grad((q: Value) => sum(prototypeDistances(q, [[3, 4]], 'cosine')))(tensor([[0, 0]]))
    close(flat(slope), [-0.6, -0.8])
  })
})

describe('prototypeLogits and prototypicalLoss', () => {
  const support = [
    [0, 0],
    [4, 0],
  ]

  it('are minus the scaled distances to the prototypes', () => {
    close(flat(prototypeLogits(support, 2, 1, [[1, 0]])), [-1, -9])
    close(flat(prototypeLogits(support, 2, 1, [[1, 0]], { scale: 0.5 })), [-0.5, -4.5])
  })

  it('give the cross-entropy of the softmax over those logits', () => {
    // The query (1, 0) of class 0: logits (-1, -9), loss log(1 + e^-8). Of class 1: loss log(1 + e^8).
    close([item(prototypicalLoss(support, 2, 1, [[1, 0]], { labels: [0] }))], [Math.log(1 + Math.exp(-8))])
    close([item(prototypicalLoss(support, 2, 1, [[1, 0]], { labels: [1] }))], [Math.log(1 + Math.exp(8))])
  })

  it('takes the queries in equal class blocks when no labels are given', () => {
    const queries = [
      [1, 0],
      [3, 0],
    ]
    const byBlocks = item(prototypicalLoss(support, 2, 1, queries))
    const byLabels = item(prototypicalLoss(support, 2, 1, queries, { labels: [0, 1] }))
    expect(byBlocks).toBeCloseTo(byLabels, 12)
    expect(() =>
      prototypicalLoss(support, 2, 1, [
        [1, 0],
        [2, 0],
        [3, 0],
      ]),
    ).toThrow(/class blocks/)
  })

  it('has the gradient of the logistic loss on a two-class problem', () => {
    // With one shot each, d = |q - s1|^2 - |q - s0|^2 = 16 - 8 q for support (0) and (4), so the loss of class 0 is softplus(d)
    // ... log(1 + exp(-(d1 - d0))) with d1 - d0 = (q - 4)^2 - q^2 = 16 - 8q: loss = log(1 + exp(-(16 - 8q))).
    const loss = (q: Value): Value => prototypicalLoss([[0], [4]], 2, 1, q, { labels: [0] })
    const g = grad((q: Value) => loss(q))(tensor([[1]]))
    // d/dq log(1 + e^{-(16 - 8q)}) = 8 sigma(-(16 - 8q)) ... at q = 1 the margin is 8, the gradient is 8 / (1 + e^8).
    const expected = 8 / (1 + Math.exp(8))
    // Both the support and the query move the loss; the query gradient alone is checked.
    close(flat(g), [expected], 8)
  })

  it('prefers a tight, well separated embedding to a mixed one under cosine and scale 10', () => {
    const tight = item(
      prototypicalLoss(
        [
          [1, 0],
          [0, 1],
        ],
        2,
        1,
        [
          [1, 0.1],
          [0.1, 1],
        ],
        { metric: 'cosine', scale: 10 },
      ),
    )
    const mixed = item(
      prototypicalLoss(
        [
          [1, 0],
          [0, 1],
        ],
        2,
        1,
        [
          [0.1, 1],
          [1, 0.1],
        ],
        { metric: 'cosine', scale: 10 },
      ),
    )
    expect(tight).toBeLessThan(0.01)
    expect(mixed).toBeGreaterThan(5)
  })
})
