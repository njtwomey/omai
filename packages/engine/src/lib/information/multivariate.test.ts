import { describe, expect, it } from 'vitest'
import { item, reshape, sum, tensor, toArray, transpose, type Value } from '../tensor/index.ts'
import * as I from './index.ts'

/** Three copies of one fair bit. */
const copies = [
  [
    [0.5, 0],
    [0, 0],
  ],
  [
    [0, 0],
    [0, 0.5],
  ],
]
/** The third bit is the exclusive or of two fair independent bits. */
const parity = [
  [
    [0.25, 0],
    [0, 0.25],
  ],
  [
    [0, 0.25],
    [0.25, 0],
  ],
]
/** Three fair independent bits. */
const independent = [
  [
    [0.125, 0.125],
    [0.125, 0.125],
  ],
  [
    [0.125, 0.125],
    [0.125, 0.125],
  ],
]
/** An arbitrary table of counts with every kind of dependence in it. */
const counts = [
  [
    [4, 1, 0],
    [2, 3, 1],
  ],
  [
    [1, 2, 5],
    [0, 4, 2],
  ],
  [
    [3, 0, 2],
    [1, 1, 6],
  ],
]
const bits = { base: 2 }
const num = (v: Value): number => item(v)

describe('total correlation, dual total correlation and O-information', () => {
  it('count what is shared among three bits by hand', () => {
    // Copies: H = 1, each H(X_i) = 1, each H(X_i | the others) = 0.
    expect(num(I.totalCorrelation(copies, bits))).toBeCloseTo(2, 12)
    expect(num(I.dualTotalCorrelation(copies, bits))).toBeCloseTo(1, 12)
    expect(num(I.oInformation(copies, bits))).toBeCloseTo(1, 12)
    // Parity: H = 2, each H(X_i) = 1, each H(X_i | the others) = 0, so the shared part is the whole of it.
    expect(num(I.totalCorrelation(parity, bits))).toBeCloseTo(1, 12)
    expect(num(I.dualTotalCorrelation(parity, bits))).toBeCloseTo(2, 12)
    expect(num(I.oInformation(parity, bits))).toBeCloseTo(-1, 12)
    for (const f of [I.totalCorrelation, I.dualTotalCorrelation, I.oInformation])
      expect(Math.abs(num(f(independent, bits)))).toBeLessThan(1e-12)
  })

  it('are the mutual information for two variables, and the O-information is then zero', () => {
    const two = [
      [3, 1, 0],
      [1, 4, 2],
    ]
    const mi = num(I.mutualInformation(two))
    expect(num(I.totalCorrelation(two))).toBeCloseTo(mi, 12)
    expect(num(I.dualTotalCorrelation(two))).toBeCloseTo(mi, 12)
    expect(Math.abs(num(I.oInformation(two)))).toBeLessThan(1e-12)
  })

  it('obey the chain rule and the conditional-entropy form', () => {
    // TC(X, Y, Z) = I(X; Y) + I(X, Y; Z), and DTC = H - sum of H(X_i | the others).
    const p = tensor(counts)
    const xy = reshape(p, [6, 3])
    const total = num(I.mutualInformation(sum(p, 2))) + num(I.mutualInformation(xy))
    expect(num(I.totalCorrelation(p))).toBeCloseTo(total, 12)
    let rest = 0
    for (const axis of [0, 1, 2])
      rest += num(
        I.conditionalEntropy(
          p,
          [0, 1, 2].filter((a) => a !== axis),
        ),
      )
    expect(num(I.dualTotalCorrelation(p))).toBeCloseTo(num(I.jointEntropy(p)) - rest, 12)
  })

  it('do not depend on the order of the variables or the scale of the table', () => {
    const p = tensor(counts)
    const swapped = transpose(p, [2, 0, 1])
    for (const f of [I.totalCorrelation, I.dualTotalCorrelation, I.oInformation]) {
      expect(num(f(swapped))).toBeCloseTo(num(f(p)), 12)
      expect(num(f(tensor(counts.map((a) => a.map((b) => b.map((c) => 7 * c))))))).toBeCloseTo(num(f(p)), 12)
    }
  })

  it('refuse a single variable and read four', () => {
    expect(() => I.totalCorrelation([0.5, 0.5])).toThrow('at least two axes')
    expect(() => I.dualTotalCorrelation([0.5, 0.5])).toThrow('at least two axes')
    const four = tensor([
      [
        [
          [1, 0],
          [0, 0],
        ],
        [
          [0, 0],
          [0, 0],
        ],
      ],
      [
        [
          [0, 0],
          [0, 0],
        ],
        [
          [0, 0],
          [0, 1],
        ],
      ],
    ])
    expect(num(I.totalCorrelation(four, bits))).toBeCloseTo(3, 12)
    expect(num(I.dualTotalCorrelation(four, bits))).toBeCloseTo(1, 12)
  })
})

describe('variation of information', () => {
  it('is H(X | Y) + H(Y | X), zero for the same partition and the sum of entropies for independent ones', () => {
    const t = [
      [4, 1, 0],
      [1, 3, 2],
    ]
    const both = num(I.conditionalEntropy(t, 0)) + num(I.conditionalEntropy(t, 1))
    expect(num(I.variationOfInformation(t))).toBeCloseTo(both, 12)
    expect(
      num(
        I.variationOfInformation([
          [2, 0],
          [0, 3],
        ]),
      ),
    ).toBeCloseTo(0, 12)
    // The same partition under other names: the table is a permutation matrix.
    expect(
      num(
        I.variationOfInformation([
          [0, 2, 0],
          [3, 0, 0],
          [0, 0, 1],
        ]),
      ),
    ).toBeCloseTo(0, 12)
    const independent2 = [
      [1, 1],
      [1, 1],
    ]
    expect(num(I.variationOfInformation(independent2, bits))).toBeCloseTo(2, 12)
    expect(num(I.variationOfInformation(independent2, { normalised: true }))).toBeCloseTo(1, 12)
  })

  it('is symmetric, satisfies the triangle inequality among clusterings and normalises into [0, 1]', () => {
    const p = tensor(counts)
    const vi = (joint: Value): number => num(I.variationOfInformation(joint))
    const ab = sum(p, 2)
    const bc = sum(p, 0)
    const ac = sum(p, 1)
    expect(vi(transpose(ab, [1, 0]))).toBeCloseTo(vi(ab), 12)
    expect(vi(ac)).toBeLessThanOrEqual(vi(ab) + vi(bc) + 1e-12)
    expect(vi(ab)).toBeLessThanOrEqual(vi(ac) + vi(bc) + 1e-12)
    expect(vi(bc)).toBeLessThanOrEqual(vi(ab) + vi(ac) + 1e-12)
    const normalised = num(I.variationOfInformation(ab, { normalised: true }))
    expect(normalised).toBeGreaterThan(0)
    expect(normalised).toBeLessThanOrEqual(1)
    expect(
      num(
        I.variationOfInformation(
          [
            [0, 0],
            [0, 4],
          ],
          { normalised: true },
        ),
      ),
    ).toBe(0)
  })

  it('compares two clusterings of the same items from their labels', () => {
    const first = ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c']
    const second = [0, 0, 1, 1, 1, 1, 2, 2]
    const table = I.countTable(first, second)
    // Cluster c is the same in both; a and b are cut differently.
    expect(toArray(table)).toEqual([
      [2, 1, 0],
      [0, 3, 0],
      [0, 0, 2],
    ])
    // H(X | Y) = (4 / 8) h(1 / 4) and H(Y | X) = (3 / 8) h(1 / 3), which add up to exactly three quarters of a bit.
    expect(num(I.variationOfInformation(table, bits))).toBeCloseTo(0.75, 12)
    expect(() => I.variationOfInformation(counts)).toThrow('2 axes')
  })
})

describe('countTable', () => {
  it('counts paired samples into a table with one axis per variable', () => {
    expect(toArray(I.countTable([0, 0, 1, 1, 1], ['a', 'b', 'b', 'b', 'a']))).toEqual([
      [1, 1],
      [1, 2],
    ])
    const three = I.countTable([0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 0, 1])
    expect(three.shape).toEqual([2, 2, 2])
    expect(num(sum(three))).toBe(4)
    expect(num(I.oInformation(three, bits))).toBeCloseTo(-1, 12)
  })

  it('refuses no variables, columns of different lengths and no samples', () => {
    expect(() => I.countTable()).toThrow('at least one variable')
    expect(() => I.countTable([0, 1], [0])).toThrow('differ in length')
    expect(() => I.countTable([], [])).toThrow('no samples')
  })
})
