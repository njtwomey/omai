import { describe, expect, it } from 'vitest'
import { wls } from '../causal/_dense.ts'
import { families } from '../dists/index.ts'
import { fitGlm } from '../optim/index.ts'
import { toFlat } from '../tensor/index.ts'
import { bayesianLinearFit } from './bayesian.ts'
import { designOf } from './design.ts'
import { expectileObjective, expectileProblemOf } from './expectile.ts'
import { glsFit } from './gls.ts'
import { glmCovariance, olsSummary } from './inference.ts'
import { leastSquaresSolve } from './solvers.ts'
import { subsetRegression } from './subset.ts'
import { tobitObjective, tobitProblemOf } from './tobit.ts'

// The weighted Gram matrices of the fits are formed by one shared kernel (weightedGram in numerics/linalg/blas.ts). The
// kernel keeps the order of the sums and the form of each product of the loops it replaced, so a fit gives the same bits as
// before. These tests pin that: every number below was recorded from the hand-written loops (the code before the kernel),
// as a digest of the bit patterns of each result and the first values in full. The data use only +, * and / on small
// integers, which round the same on every platform. A wrong choice of triangle in a weighted sum changes the last bit of
// some entries, and the digest then differs.

const n = 70
const d = 6
const rows = Array.from({ length: n }, (_, i) =>
  Array.from({ length: d }, (_, j) => ((i * i * 3 + j * 7 + 2) % 13) / 11 + (j + 1) / 9),
)
const yReal = rows.map((row, i) => (row[0] ?? 0) * 1.3 - (row[1] ?? 0) / 3 + ((i * 5) % 7) / 9)
const yBin = rows.map((row, i) => ((row[0] ?? 0) + (row[2] ?? 0) / 3 + ((i * 3) % 5) / 7 > 1.45 ? 1 : 0))
const w = Array.from({ length: n }, (_, i) => (1 + ((i * 7) % 5)) / 3 + 1 / (i + 3))
// The same weights with a zero on every sixth row: the rows the kernel is asked to skip.
const wz = w.map((v, i) => (i % 6 === 4 ? 0 : v))
const theta = Array.from({ length: d + 1 }, (_, j) => (j % 2 === 0 ? 0.4 : -0.2) / (j + 1))
const flat2 = (m: readonly (readonly number[])[]): number[] => m.flat()

/** A 64-bit digest (two FNV-1a lanes) of the bit patterns of the numbers: equal only for the same bits. */
function digest(values: ArrayLike<number>): string {
  const words = new Uint32Array(Float64Array.from(values).buffer)
  let a = 0x811c9dc5
  let b = 0x9747b28c
  for (const word of words) {
    a = Math.imul(a ^ word, 16777619) >>> 0
    b = Math.imul(b ^ word, 0x01000193 + 2) >>> 0
  }
  return `${a.toString(16).padStart(8, '0')}${b.toString(16).padStart(8, '0')}`
}

const cases: Record<string, () => ArrayLike<number>> = {
  'the covariance of GLM estimates (X^T W X)^-1 phi': () =>
    glmCovariance(designOf({ x: rows, y: yReal, weights: w }, 'gram'), w, 0.7, true),
  'weighted least squares, HC0 standard errors (bread and meat)': () =>
    olsSummary({ x: rows, y: yReal, weights: w }, { covType: 'HC0' }).table.standardErrors ?? [],
  'weighted least squares, HC3 standard errors (bread and meat)': () =>
    olsSummary({ x: rows, y: yReal, weights: w }, { covType: 'HC3' }).table.standardErrors ?? [],
  'IRLS coefficients with prior weights, a zero weight on every sixth row and a ridge': () =>
    toFlat(
      fitGlm(
        {
          x: rows,
          y: yBin,
          weights: wz,
          family: families.binomial(),
          link: families.logit(),
          fitIntercept: true,
          penalty: { l2: 0.02 },
        },
        { kind: 'irls' },
      ).x,
    ),
  'IRLS path, every iterate': () =>
    toFlat(
      fitGlm(
        {
          x: rows,
          y: yBin,
          weights: wz,
          family: families.binomial(),
          link: families.logit(),
          fitIntercept: true,
          penalty: { l2: 0.02 },
        },
        { kind: 'irls' },
      ).path,
    ),
  'expectile Hessian': () =>
    expectileObjective(expectileProblemOf({ x: rows, y: yReal, weights: w }, { tau: 0.3, alpha: 0.05 }, 'gram'), theta)
      .hessian,
  'expectile gradient': () =>
    expectileObjective(expectileProblemOf({ x: rows, y: yReal, weights: w }, { tau: 0.3, alpha: 0.05 }, 'gram'), theta)
      .gradient,
  'tobit Hessian': () =>
    tobitObjective(
      tobitProblemOf(
        { x: rows, y: yReal.map((v) => Math.min(Math.max(v, 0.2), 1.6)), weights: w },
        { lower: 0.2, upper: 1.6 },
        'gram',
      ),
      [...theta, 1.1],
    ).hessian,
  'weighted least squares of the causal module, bread': () =>
    wls(Float64Array.from(rows.flat()), n, d, yReal, wz).bread,
  'weighted least squares of the causal module, coefficients': () =>
    wls(Float64Array.from(rows.flat()), n, d, yReal, wz).beta,
  'unweighted least squares of the causal module, bread': () => wls(Float64Array.from(rows.flat()), n, d, yReal).bread,
  'Bayesian linear regression, posterior precision': () =>
    flat2(bayesianLinearFit(designOf({ x: rows, y: yReal }, 'gram'), { alpha: 0.7, beta: 2.1 }).precision),
  'Bayesian linear regression, posterior mean': () =>
    bayesianLinearFit(designOf({ x: rows, y: yReal }, 'gram'), { alpha: 0.7, beta: 2.1 }).mean,
  'ridge by Cholesky of the normal equations, weighted': () =>
    leastSquaresSolve(designOf({ x: rows, y: yReal, weights: w }, 'gram'), 0.3, true, 'cholesky').coef,
  'generalised least squares, covariance of the estimates': () =>
    flat2(glsFit({ x: rows, y: yReal }, { sigma: w }).covariance),
  'best subset regression, coefficients': () =>
    subsetRegression({ method: 'best', criterion: 'bic' }).fit({ x: rows, y: yReal }).params.coef,
}

/** What each case gave before the kernel: the digest of all its values and the first of them. */
const pinned: Record<string, { readonly digest: string; readonly head: readonly number[] }> = {
  'the covariance of GLM estimates (X^T W X)^-1 phi': {
    digest: 'db6d1c463b01f105',
    head: [0.2543889073741654, 0.06380667628239083, 0.015779668539952732],
  },
  'weighted least squares, HC0 standard errors (bread and meat)': {
    digest: 'b42e588c1fd900cf',
    head: [0.13810223446260878, 0.10478414651921682, 0.09149059834691864],
  },
  'weighted least squares, HC3 standard errors (bread and meat)': {
    digest: '4392346dc2259af4',
    head: [0.15427900602586495, 0.1211594178774949, 0.10391392463730321],
  },
  'IRLS coefficients with prior weights, a zero weight on every sixth row and a ridge': {
    digest: '01302fd183a4e490',
    head: [2.6535238306327384, -0.674269132136597, 0.4444520761015527],
  },
  'IRLS path, every iterate': {
    digest: 'c7c1d4211b21a936',
    head: [2.4957633226538376, -0.512353960043357, 0.4141786108202117],
  },
  'expectile Hessian': {
    digest: '289f0e7b6d2543a4',
    head: [0.39259564435246075, 0.34079963404955116, 0.35218187831802844],
  },
  'expectile gradient': {
    digest: '8c5cc523de9aeffe',
    head: [-0.27953077475825977, -0.2579329671243936, -0.2756101964342852],
  },
  'tobit Hessian': { digest: '8a19e537285f993a', head: [0.5096830395950372, 0.4736324117515551, 0.5184260562508819] },
  'weighted least squares of the causal module, bread': {
    digest: '3dc04949ef9a237a',
    head: [0.39923725563432566, 0.0997034905664448, 0.020808805264531983],
  },
  'weighted least squares of the causal module, coefficients': {
    digest: 'db398bf464b9aea3',
    head: [1.1857857481995495, -0.3751113076183117, -0.18722376326958567],
  },
  'unweighted least squares of the causal module, bread': {
    digest: '1ae7bdc37159b6fc',
    head: [0.3900676246841145, 0.09763313609501419, 0.02603550295891366],
  },
  'Bayesian linear regression, posterior precision': {
    digest: '5cf219c95cd05ef8',
    head: [81.43161922252833, 75.2726048362412, 80.64334251606981],
  },
  'Bayesian linear regression, posterior mean': {
    digest: '2e2537450215b2dc',
    head: [1.4044937872866665, -0.2555466054306539, -0.010386233546463952],
  },
  'ridge by Cholesky of the normal equations, weighted': {
    digest: '418e80b2a57d3d99',
    head: [1.1469049278601122, -0.37510135428272956, -0.06499737034821682],
  },
  'generalised least squares, covariance of the estimates': {
    digest: 'bf3f5f9955b802f4',
    head: [0.018990764625377927, 0.004740479696531186, 0.0012594320757550465],
  },
  'best subset regression, coefficients': {
    digest: '9578ece98927fd12',
    head: [1.3553895259220798, -0.30597713715665836, 0],
  },
}

describe('the fits that form a weighted Gram matrix give the bits of the loops the kernel replaced', () => {
  for (const [name, run] of Object.entries(cases))
    it(name, () => {
      const values = run()
      const want = pinned[name]
      expect(want, name).toBeDefined()
      expect(values.length).toBeGreaterThan(0)
      expect(Array.from(values).slice(0, want?.head.length)).toEqual(want?.head)
      expect(digest(values)).toBe(want?.digest)
    })
})
