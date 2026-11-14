// Accuracy tests from the numerics review (docs/numerics-review.md): each family is checked against mpmath values at
// 50 digits on the point of the review's reproduction and on a small grid around it (signs, branch changes, tails).
// A reference row is [arguments..., value]; the generating call is stated above each group, e.g.
//   /Users/nialltwomey/workspace/whitebox-js/.venv/bin/python -c "import mpmath as m; m.mp.dps = 50; print(m.beta(-0.5, 3.5))"

import { describe, expect, it } from 'vitest'
import { item } from '../../tensor/index.ts'
import * as S from './index.ts'

/** Relative error |got - ref| / |ref| (absolute when the reference is 0). */
function rel(got: number, ref: number): number {
  return ref === 0 ? Math.abs(got) : Math.abs(got - ref) / Math.abs(ref)
}

function expectClose(label: string, got: number, ref: number, tol: number): void {
  const err = rel(got, ref)
  expect(err <= tol, `${label}: got ${got}, reference ${ref}, relative error ${err} > ${tol}`).toBe(true)
}

describe('F01 and F14: beta and binom keep the sign for negative non-integer arguments and do not overflow', () => {
  // mpmath.beta(a, b) at 50 digits.
  const betaRows: readonly (readonly [number, number, number])[] = [
    [-0.5, 3.5, -5.8904862254808625],
    [-0.5, 1, -2.0],
    [-1.5, 4.25, 12.173838644927699],
    [-2.5, 0.75, -0.41934908215745725],
    [-3.2, 6.1, 53.715573126407676],
    [-0.1, 2.3, -11.315837814122201],
    [-4.5, 7.5, -56.15596868291755],
    [-0.3, 0.2, 1.858821231949958],
    [-2.5, 2.7, -0.31806898515684384],
    [-1.5, 1.0, -0.6666666666666666],
    [-30.5, 40.25, -527130453.4470733],
    [-120.5, 125.3, -15347690.711701587],
    // F14: gamma(a) gamma(b) overflows although the beta function is small.
    [170, 1e-5, 99994.29010117406],
    [1e-5, 170, 99994.29010117406],
    [150.5, 1e-7, 9999994.412148833],
    [100, 0.001, 994.8368148237912],
  ]
  it('beta matches mpmath to 1e-12 on the review grid, in both argument orders', () => {
    for (const [a, b, ref] of betaRows) {
      expectClose(`beta(${a}, ${b})`, item(S.beta(a, b)), ref, 1e-12)
      expectClose(`beta(${b}, ${a})`, item(S.beta(b, a)), ref, 1e-12)
    }
  })
  it('beta is 0 where a + b is a pole of gamma and the others are not', () => {
    expect(item(S.beta(0.5, -0.5))).toBe(0)
    expect(item(S.beta(2.5, -4.5))).toBe(0)
  })

  // mpmath.binomial(n, k) at 50 digits.
  const binomRows: readonly (readonly [number, number, number])[] = [
    [1, 2.5, -0.08488263631567751],
    [2.5, 3, 0.3125],
    [-0.5, 3, -0.3125],
    [-2.5, 4, 9.0234375],
    [10.3, 2.5, 84.29846211007562],
    [7.5, 11.2, -0.00023127712290533524],
    [3, 4.5, -0.03233624240597239],
    [0.5, 0.5, 1.0],
    [-1.5, 3.25, -1.5973134727502003],
    [20.5, 30.7, 4.044153802308681e-10],
    [5.5, 70.25, 8.358832984703038e-11],
  ]
  it('binom matches mpmath to 1e-12 for non-integer arguments', () => {
    for (const [n, k, ref] of binomRows) expectClose(`binom(${n}, ${k})`, item(S.binom(n, k)), ref, 1e-12)
  })
})
