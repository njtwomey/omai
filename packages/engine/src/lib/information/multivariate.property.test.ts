import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../testing/arbitrary.ts'
import { item, sum, tensor, transpose } from '../tensor/index.ts'
import * as I from './index.ts'

/** A table of weights [2, 3, 2]: three variables with every cell possible. */
const table3 = fc
  .array(fc.double({ min: 0.01, max: 1, noNaN: true }), { minLength: 12, maxLength: 12 })
  .map((w) => tensor([0, 1].map((i) => [0, 1, 2].map((j) => [0, 1].map((k) => w[i * 6 + j * 2 + k] ?? 1)))))

describe('multivariate information inequalities (property)', () => {
  it('the total and dual total correlation are not negative, and the dual is at most the joint entropy', () => {
    fc.assert(
      fc.property(table3, (p) => {
        expect(item(I.totalCorrelation(p))).toBeGreaterThanOrEqual(-1e-12)
        expect(item(I.dualTotalCorrelation(p))).toBeGreaterThanOrEqual(-1e-12)
        expect(item(I.dualTotalCorrelation(p))).toBeLessThanOrEqual(item(I.jointEntropy(p)) + 1e-12)
      }),
      { numRuns: RUNS },
    )
  })

  it('the O-information is the difference of the two and is the same in every order of the variables', () => {
    fc.assert(
      fc.property(table3, (p) => {
        const o = item(I.oInformation(p))
        expect(o).toBeCloseTo(item(I.totalCorrelation(p)) - item(I.dualTotalCorrelation(p)), 12)
        expect(item(I.oInformation(transpose(p, [1, 2, 0])))).toBeCloseTo(o, 12)
        expect(item(I.oInformation(transpose(p, [2, 1, 0])))).toBeCloseTo(o, 12)
      }),
      { numRuns: RUNS },
    )
  })

  it('the variation of information is a metric on the pairs of a three-way table', () => {
    fc.assert(
      fc.property(table3, (p) => {
        const vi = (joint: ReturnType<typeof sum>): number => item(I.variationOfInformation(joint))
        const ab = sum(p, 2)
        const bc = sum(p, 0)
        const ac = sum(p, 1)
        expect(vi(ac)).toBeLessThanOrEqual(vi(ab) + vi(bc) + 1e-12)
        expect(vi(ab)).toBeLessThanOrEqual(vi(ac) + vi(bc) + 1e-12)
        expect(item(I.variationOfInformation(ab, { normalised: true }))).toBeLessThanOrEqual(1 + 1e-12)
        expect(vi(transpose(ab, [1, 0]))).toBeCloseTo(vi(ab), 12)
      }),
      { numRuns: RUNS },
    )
  })
})
