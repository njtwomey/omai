/**
 * Tests for the parts of the penalised least-squares numerics that the fit caches: the Gram product kept per design and
 * weights, the influence-matrix diagonal worked out when it is read, and the log pseudo-determinant of the penalty from
 * closed forms. Each is checked against the plain computation it replaces.
 */

import { describe, expect, it } from 'vitest'
import { dsyev, solve } from '../numerics/linalg/index.ts'
import { fromStorage, matmul, mul, reshape, toFlat, transpose } from '../tensor/index.ts'
import {
  assemblePenalty,
  buildDesign,
  GAM_DEFAULTS,
  gamProblem,
  gram,
  type PenaltyStructure,
  penaltyLogDet,
  penaltyStructure,
  s,
  solvePenalised,
  te,
} from './index.ts'

const frac = (v: number): number => v - Math.floor(v)
/** A deterministic pseudo-random number in [0, 1) for row i and column j. */
const u = (i: number, j: number): number => frac(Math.sin(i * 12.9898 + j * 78.233 + 1.7) * 43758.5453)

/** `X' diag(w) X` and `X' diag(w) z` by the definition, with the tensor operations. */
function reference(
  X: Float64Array,
  n: number,
  p: number,
  w: Float64Array,
  z: Float64Array,
): { xtwx: Float64Array; xtwz: Float64Array } {
  // A row of weight zero is not in the sums, whatever it holds (a NaN would poison the product).
  const clean = Float64Array.from(X, (v, k) => ((w[Math.floor(k / p)] ?? 0) === 0 ? 0 : v))
  const Xt = fromStorage(clean, [n, p], 'float64')
  const W = reshape(fromStorage(w, [n], 'float64'), [n, 1])
  const xtwx = matmul(transpose(Xt), mul(W, Xt))
  const xtwz = matmul(transpose(Xt), mul(W, reshape(fromStorage(z, [n], 'float64'), [n, 1])))
  return { xtwx: Float64Array.from(toFlat(xtwx)), xtwz: Float64Array.from(toFlat(xtwz)) }
}

const expectClose = (actual: ArrayLike<number>, expected: ArrayLike<number>, tol: number): void => {
  expect(actual.length).toBe(expected.length)
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs((actual[i] ?? Number.NaN) - (expected[i] ?? 0)), `entry ${i}`).toBeLessThanOrEqual(
      tol * (1 + Math.abs(expected[i] ?? 0)),
    )
  }
}

describe('the Gram product', () => {
  const n = 25
  const p = 4
  const X = Float64Array.from({ length: n * p }, (_, k) => u(Math.floor(k / p), k % p) - 0.5)
  const z = Float64Array.from({ length: n }, (_, i) => u(i, 7))

  it("is X'WX and X'Wz of the rows with a nonzero weight", () => {
    const w = Float64Array.from({ length: n }, (_, i) => (i % 4 === 0 ? 0 : 0.5 + u(i, 3)))
    const g = gram(X, n, p, w, z)
    const want = reference(X, n, p, w, z)
    expectClose(g.xtwx, want.xtwx, 1e-13)
    expectClose(g.xtwz, want.xtwz, 1e-13)
  })

  it('leaves out a row of weight zero whatever the row holds', () => {
    const dirty = Float64Array.from(X)
    for (let a = 0; a < p; a++) dirty[3 * p + a] = Number.NaN
    const w = Float64Array.from({ length: n }, (_, i) => (i === 3 ? 0 : 1))
    const g = gram(dirty, n, p, w, z)
    expect(Array.from(g.xtwx).every(Number.isFinite)).toBe(true)
    expectClose(g.xtwx, reference(dirty, n, p, w, z).xtwx, 1e-13)
  })

  it('forms the product once for one set of weights and follows the working response', () => {
    const w = Float64Array.from({ length: n }, (_, i) => 1 + u(i, 5))
    const first = gram(X, n, p, w, z)
    const z2 = Float64Array.from(z, (v, i) => v * 2 + i)
    const second = gram(X, n, p, Float64Array.from(w), z2)
    expect(second.xtwx).toBe(first.xtwx)
    expectClose(second.xtwz, reference(X, n, p, w, z2).xtwz, 1e-13)
    expectClose(first.xtwz, reference(X, n, p, w, z).xtwz, 1e-13)
  })

  it('is not taken from an earlier set of weights, including the same array written to in place', () => {
    const w = Float64Array.from({ length: n }, (_, i) => 1 + u(i, 5))
    const before = gram(X, n, p, w, z)
    w[7] = (w[7] ?? 0) + 0.25
    const after = gram(X, n, p, w, z)
    expect(after.xtwx).not.toBe(before.xtwx)
    expectClose(after.xtwx, reference(X, n, p, w, z).xtwx, 1e-13)
    // The first product is untouched by the second call, and the weights it was formed with come back.
    w[7] = (w[7] ?? 0) - 0.25
    expectClose(gram(X, n, p, w, z).xtwx, before.xtwx, 0)
  })

  it('keeps several sets of weights of one design apart', () => {
    const wa = Float64Array.from({ length: n }, (_, i) => 1 + u(i, 1))
    const wb = Float64Array.from({ length: n }, (_, i) => 2 + u(i, 2))
    const a1 = gram(X, n, p, wa, z)
    const b1 = gram(X, n, p, wb, z)
    expect(gram(X, n, p, wa, z).xtwx).toBe(a1.xtwx)
    expect(gram(X, n, p, wb, z).xtwx).toBe(b1.xtwx)
    expect(a1.xtwx).not.toBe(b1.xtwx)
  })
})

describe('the influence-matrix diagonal of a penalised solution', () => {
  const x = Array.from({ length: 60 }, (_, i) => [u(i, 0)])
  const y = x.map((r, i) => Math.sin(5 * (r[0] ?? 0)) + 0.2 * (u(i, 4) - 0.5))
  const problem = gamProblem(x, y, { ...GAM_DEFAULTS, terms: [s(0, { k: 8 })] })
  const { design, structure } = problem
  const p = design.p
  const g = gram(design.X, 60, p, new Float64Array(60).fill(1), Float64Array.from(y))

  for (const logLambda of [-4, 0, 6]) {
    it(`is diag((X'WX + S)^-1 X'WX), as a dense solve gives it, at log lambda ${logLambda}`, () => {
      const S = assemblePenalty(structure, [logLambda])
      const sol = solvePenalised(g, S)
      const A = Float64Array.from(g.xtwx, (v, i) => v + (S[i] ?? 0))
      const M = toFlat(solve(fromStorage(A, [p, p], 'float64'), fromStorage(g.xtwx, [p, p], 'float64')) as never)
      const want = Array.from({ length: p }, (_, c) => M[c * p + c] ?? 0)
      expectClose(sol.edf, want, 1e-8)
      expect(sol.edfTotal).toBeCloseTo(
        want.reduce((a, b) => a + b, 0),
        8,
      )
      // Read again, it is the same array.
      expect(sol.edf).toBe(sol.edf)
    })
  }

  it('is there when the solution is copied into a plain object', () => {
    const sol = solvePenalised(g, assemblePenalty(structure, [0]))
    const copy = { ...sol }
    expect(copy.edf).toBeInstanceOf(Float64Array)
    expect(copy.edfTotal).toBe(sol.edfTotal)
  })
})

/** The log pseudo-determinant of the assembled penalty from the eigenvalues of each term's penalty, as it was first computed. */
function eigenLogDet(structure: PenaltyStructure, logLambda: readonly number[]): number {
  let logDet = 0
  for (const t of structure.terms) {
    const S = new Float64Array(t.size * t.size)
    for (const b of t.blocks) {
      const blk = structure.blocks[b]
      if (blk === undefined) continue
      for (let i = 0; i < S.length; i++) S[i] = (S[i] ?? 0) + Math.exp(logLambda[b] ?? 0) * (blk.matrix[i] ?? 0)
    }
    const w = Array.from(dsyev(S, t.size).w).sort((a, b) => b - a)
    for (let i = 0; i < t.rank; i++) logDet += Math.log(Math.max(w[i] ?? 0, 1e-300))
  }
  return logDet
}

describe('the log pseudo-determinant of the penalty', () => {
  const x = Array.from({ length: 80 }, (_, i) => [u(i, 0), u(i, 1)])

  it('is rank log lambda plus a constant for a term with one penalty', () => {
    const structure = penaltyStructure(buildDesign(x, [s(0, { k: 9 }), s(1, { k: 7 })]))
    const rank = structure.terms.map((t) => t.rank)
    const base = penaltyLogDet(structure, [0, 0]).logDet
    for (const [a, b] of [
      [-8, 3],
      [2, -2],
      [10, 15],
    ] as const) {
      const got = penaltyLogDet(structure, [a, b]).logDet
      expect(Math.abs(got - (base + (rank[0] ?? 0) * a + (rank[1] ?? 0) * b))).toBeLessThanOrEqual(1e-11)
    }
  })

  it('agrees with the eigenvalues of the assembled penalties for terms with several penalties', () => {
    const hyper = { ...GAM_DEFAULTS, terms: [te([0, 1], { k: [5, 5] }), s(0, { k: 8, select: true })] }
    const { structure } = gamProblem(
      x,
      x.map((r) => r[0] ?? 0),
      hyper,
    )
    expect(structure.blocks.length).toBe(4)
    for (const logLambda of [
      [-6, -6, -6, -6],
      [-1, 2, 0, 3],
      [0, 0, 0, 0],
      [3, -2, 9, 1],
      [8, 8, 8, 8],
      [16, 16, 16, 16],
    ]) {
      const got = penaltyLogDet(structure, logLambda)
      // The eigenvalues of a penalty whose weights are e^5 apart are known to about 1e-11 of the largest; the closed forms are not
      // limited by that, so the two agree to the eigenvalue route's accuracy.
      expect(Math.abs(got.logDet - eigenLogDet(structure, logLambda)), logLambda.join()).toBeLessThanOrEqual(1e-7)
      expect(got.nullDim).toBe(structure.p - structure.terms.reduce((a, t) => a + t.rank, 0))
    }
  })

  it('is the eigenvalue route itself where a smoothing parameter is beyond e^16 (the criterion is rounding noise there)', () => {
    const hyper = { ...GAM_DEFAULTS, terms: [te([0, 1], { k: [5, 5] }), s(0, { k: 8, select: true })] }
    const { structure } = gamProblem(
      x,
      x.map((r) => r[0] ?? 0),
      hyper,
    )
    for (const logLambda of [
      [-3, 17, 4, 25],
      [20, 20, 20, 20],
      [0, 0, 0, 30],
    ]) {
      expect(penaltyLogDet(structure, logLambda).logDet, logLambda.join()).toBe(eigenLogDet(structure, logLambda))
    }
  })

  it('is the eigenvalue route itself, bit for bit, when asked to be exact', () => {
    const hyper = { ...GAM_DEFAULTS, terms: [te([0, 1], { k: [5, 5] }), s(0, { k: 8, select: true })] }
    const { structure } = gamProblem(
      x,
      x.map((r) => r[0] ?? 0),
      hyper,
    )
    for (const logLambda of [
      [-6, -6, -6, -6],
      [-1, 2, 0, 3],
      [3, -2, 9, 1],
      [8, 8, 8, 8],
    ]) {
      expect(penaltyLogDet(structure, logLambda, { exact: true }).logDet, logLambda.join()).toBe(
        eigenLogDet(structure, logLambda),
      )
    }
  })

  it('falls back on the eigenvalues for a structure whose blocks are not all there', () => {
    const structure: PenaltyStructure = {
      p: 3,
      blocks: [],
      terms: [{ offset: 0, size: 2, blocks: [5], rank: 1 }],
    }
    expect(penaltyLogDet(structure, [0]).logDet).toBe(eigenLogDet(structure, [0]))
  })

  it('has the nullity of the design: the columns no penalty reaches', () => {
    const structure = penaltyStructure(buildDesign(x, [s(0, { k: 9 })]))
    expect(penaltyLogDet(structure, [1]).nullDim).toBe(structure.p - (structure.terms[0]?.rank ?? 0))
  })
})
