/**
 * The shared kernels of the matrix-profile algorithms, private to the matrix-profile methods: STUMPY's preprocessing
 * for diagonal traversal, the z-normalised diagonal kernel (Pearson correlations updated along each diagonal, with
 * top-k insertion), the non-normalised p-norm kernel, and the profile container.
 */

import { OmaiError } from '../base/index.ts'
import { checkWindow, exclusionZone, rollingMeanStd, subsequenceStats } from '../signal/index.ts'

/** A matrix profile: for every window, its k nearest-neighbour distances and indices, and its left and right
 * nearest neighbours (before and after it in time). Rows of P and I are ascending in distance. */
export interface MatrixProfile {
  /** Window length. */
  readonly m: number
  /** Neighbours per window. */
  readonly k: number
  /** Exclusion-zone half-width used for self-joins (0 for AB-joins). */
  readonly exclusion: number
  /** Distances `[l * k]` (infinity where there is no neighbour). */
  readonly P: Float64Array
  /** Indices `[l * k]` (-1 where there is no neighbour). */
  readonly I: Int32Array
  readonly PL: Float64Array
  readonly IL: Int32Array
  readonly PR: Float64Array
  readonly IR: Int32Array
}

/** STUMPY's preprocessing for diagonal traversal (preprocess_diagonal). */
export interface DiagonalStats {
  readonly t: Float64Array
  readonly n: number
  readonly m: number
  readonly mean: Float64Array
  readonly sigmaInverse: Float64Array
  readonly meanM1: Float64Array
  readonly isFinite: Uint8Array
  readonly isConstant: Uint8Array
}

/** Prepare a series for diagonal traversal: zero-filled values, window means, inverse deviations (constant windows
 * get 1), means of windows of m - 1 for the covariance update, finiteness and constancy. */
export function prepareDiagonal(t: Float64Array, m: number): DiagonalStats {
  checkWindow(m, t.length)
  const s = subsequenceStats(t, m)
  const sigmaInverse = Float64Array.from(s.std, (v, i) => 1 / (s.isConstant[i] === 1 ? 1 : v))
  const meanM1 = rollingMeanStd(s.t, m - 1).mean
  return { t: s.t, n: t.length, m, mean: s.mean, sigmaInverse, meanM1, isFinite: s.isFinite, isConstant: s.isConstant }
}

/** Insert v into an ascending row segment, dropping the smallest (STUMPY's shift-left insertion for correlations). */
function insertLeft(rho: Float64Array, idx: Int32Array, off: number, k: number, v: number, j: number): void {
  let pos = 0
  while (pos < k && (rho[off + pos] ?? 0) < v) pos++
  // pos is the searchsorted index; shift [1, pos) left by one and place v at pos - 1.
  for (let q = 0; q < pos - 1; q++) {
    rho[off + q] = rho[off + q + 1] ?? 0
    idx[off + q] = idx[off + q + 1] ?? 0
  }
  rho[off + pos - 1] = v
  idx[off + pos - 1] = j
}

/** Insert v into an ascending row segment, dropping the largest (STUMPY's shift-right insertion for distances). */
export function insertRight(
  p: Float64Array,
  idx: Int32Array,
  off: number,
  k: number,
  v: number,
  j: number,
  side: 'left' | 'right' = 'left',
): void {
  let pos = 0
  while (pos < k && (side === 'left' ? (p[off + pos] ?? 0) < v : (p[off + pos] ?? 0) <= v)) pos++
  if (pos >= k) return
  for (let q = k - 1; q > pos; q--) {
    p[off + q] = p[off + q - 1] ?? 0
    idx[off + q] = idx[off + q - 1] ?? 0
  }
  p[off + pos] = v
  idx[off + pos] = j
}

/** The diagonals of a self-join (beyond the exclusion zone) or of an AB-join (all of them). */
export function diagonals(lA: number, lB: number, selfJoin: boolean, exclusion: number): number[] {
  const out: number[] = []
  if (selfJoin) for (let g = exclusion + 1; g < lA; g++) out.push(g)
  else for (let g = -lA + 1; g < lB; g++) out.push(g)
  return out
}

/** Correlation state of the z-normalised kernel, so it can be run diagonal batch by diagonal batch. */
export interface CorrelationState {
  readonly rho: Float64Array
  readonly I: Int32Array
  readonly rhoL: Float64Array
  readonly IL: Int32Array
  readonly rhoR: Float64Array
  readonly IR: Int32Array
}

/** A fresh correlation state for l windows and k neighbours. */
export function correlationState(l: number, k: number): CorrelationState {
  return {
    rho: new Float64Array(l * k).fill(Number.NEGATIVE_INFINITY),
    I: new Int32Array(l * k).fill(-1),
    rhoL: new Float64Array(l).fill(Number.NEGATIVE_INFINITY),
    IL: new Int32Array(l).fill(-1),
    rhoR: new Float64Array(l).fill(Number.NEGATIVE_INFINITY),
    IR: new Int32Array(l).fill(-1),
  }
}

/** The four covariance terms of the O(1) update, per window of a series: the new sample and the dropped one, each less the mean of m - 1. */
interface CovarianceTerms {
  /** `t[j + m - 1] - meanM1[j]`: the sample that enters window j. */
  readonly entering: Float64Array
  /** `t[j - 1] - meanM1[j]` (the last sample for j = 0): the sample that left. */
  readonly leaving: Float64Array
}

function covarianceTerms(s: DiagonalStats): CovarianceTerms {
  const l = s.n - s.m + 1
  const entering = new Float64Array(l)
  const leaving = new Float64Array(l)
  for (let j = 0; j < l; j++) {
    entering[j] = (s.t[j + s.m - 1] ?? 0) - (s.meanM1[j] ?? 0)
    leaving[j] = (j === 0 ? (s.t[s.n - 1] ?? 0) : (s.t[j - 1] ?? 0)) - (s.meanM1[j] ?? 0)
  }
  return { entering, leaving }
}

/** The covariance of the windows at i of a and at j of b, from their samples: where a diagonal starts, the update takes over. */
function windowCovariance(a: DiagonalStats, b: DiagonalStats, i: number, j: number): number {
  const mb = b.mean[j] ?? 0
  const ma = a.mean[i] ?? 0
  let s = 0
  for (let q = 0; q < a.m; q++) s += ((b.t[j + q] ?? 0) - mb) * ((a.t[i + q] ?? 0) - ma)
  return s * (1 / a.m)
}

/**
 * STUMPY's z-normalised diagonal kernel (_compute_diagonal): along each diagonal j = i + g, the covariance of the
 * windows by the O(1) update cov += (m - 1) / m^2 (a_j b_i - c_j d_i), the Pearson correlation, top-k insertion for
 * row i (and row j for self-joins) and the left and right neighbours. The four terms of the update depend on one index each
 * and are computed once per window, not at every pair, and with k = 1 (the default) the top-k is a running best in
 * loops of their own for a self-join and for an AB-join; any other k takes the general loop. All of them give the
 * values of the formulas written out at every pair, to the bit.
 */
export function correlationDiagonals(
  a: DiagonalStats,
  b: DiagonalStats,
  diags: readonly number[],
  state: CorrelationState,
  k: number,
  selfJoin: boolean,
): void {
  if (k === 1 && selfJoin && a === b) selfJoinDiagonals(a, diags, state)
  else if (k === 1 && !selfJoin) abJoinDiagonals(a, b, diags, state)
  else generalDiagonals(a, b, diags, state, k, selfJoin)
}

// The loops below read arrays at indices that are inside them (the windows of each series), cast and not guarded with
// `?? 0`, which makes them twice as slow; they also keep few arrays live at once, which the compiler needs for its registers.

/** {@link correlationDiagonals} for k = 1 in a self-join, both series being one. */
function selfJoinDiagonals(a: DiagonalStats, diags: readonly number[], state: CorrelationState): void {
  const m = a.m
  const l = a.n - m + 1
  const constant = (m - 1) * (1 / m) * (1 / m)
  const { entering, leaving } = covarianceTerms(a)
  const sigma = a.sigmaInverse
  const finite = a.isFinite
  const flat = a.isConstant
  const { rho, I, rhoL, IL, rhoR, IR } = state
  for (const g of diags) {
    const start = g >= 0 ? 0 : -g
    const stop = Math.min(l, l - g)
    let cov = 0
    for (let i = start; i < stop; i++) {
      const j = i + g
      // Only the first window of a diagonal is at the start of a series.
      if (i === start) cov = windowCovariance(a, a, i, j)
      else
        cov +=
          constant *
          ((entering[j] as number) * (entering[i] as number) - (leaving[j] as number) * (leaving[i] as number))
      if (finite[j] !== 1 || finite[i] !== 1) continue
      let pearson: number
      if (flat[j] === 1 && flat[i] === 1) pearson = 1
      else if (flat[j] === 1 || flat[i] === 1) pearson = 0.5
      else pearson = Math.min(1, cov * (sigma[j] as number) * (sigma[i] as number))
      if (pearson > (rho[i] as number)) {
        rho[i] = pearson
        I[i] = j
      }
      if (pearson > (rho[j] as number)) {
        rho[j] = pearson
        I[j] = i
      }
      if (i < j) {
        if (pearson > (rhoL[j] as number)) {
          rhoL[j] = pearson
          IL[j] = i
        }
        if (pearson > (rhoR[i] as number)) {
          rhoR[i] = pearson
          IR[i] = j
        }
      }
    }
  }
}

/** {@link correlationDiagonals} for k = 1 in an AB-join: only the windows of a have neighbours. */
function abJoinDiagonals(a: DiagonalStats, b: DiagonalStats, diags: readonly number[], state: CorrelationState): void {
  const m = a.m
  const lA = a.n - m + 1
  const lB = b.n - m + 1
  const constant = (m - 1) * (1 / m) * (1 / m)
  const termsB = covarianceTerms(b)
  const termsA = covarianceTerms(a)
  const enteringB = termsB.entering
  const leavingB = termsB.leaving
  const enteringA = termsA.entering
  const leavingA = termsA.leaving
  const sigmaB = b.sigmaInverse
  const sigmaA = a.sigmaInverse
  const finiteB = b.isFinite
  const finiteA = a.isFinite
  const flatB = b.isConstant
  const flatA = a.isConstant
  const { rho, I } = state
  for (const g of diags) {
    const start = g >= 0 ? 0 : -g
    const stop = Math.min(lA, lB - g)
    let cov = 0
    for (let i = start; i < stop; i++) {
      const j = i + g
      if (i === start) cov = windowCovariance(a, b, i, j)
      else
        cov +=
          constant *
          ((enteringB[j] as number) * (enteringA[i] as number) - (leavingB[j] as number) * (leavingA[i] as number))
      if (finiteB[j] !== 1 || finiteA[i] !== 1) continue
      let pearson: number
      if (flatB[j] === 1 && flatA[i] === 1) pearson = 1
      else if (flatB[j] === 1 || flatA[i] === 1) pearson = 0.5
      else pearson = Math.min(1, cov * (sigmaB[j] as number) * (sigmaA[i] as number))
      if (pearson > (rho[i] as number)) {
        rho[i] = pearson
        I[i] = j
      }
    }
  }
}

/** {@link correlationDiagonals} for any k: the top-k insertion of STUMPY's kernel. */
function generalDiagonals(
  a: DiagonalStats,
  b: DiagonalStats,
  diags: readonly number[],
  state: CorrelationState,
  k: number,
  selfJoin: boolean,
): void {
  const m = a.m
  const lA = a.n - m + 1
  const lB = b.n - m + 1
  const constant = (m - 1) * (1 / m) * (1 / m)
  const termsB = covarianceTerms(b)
  const termsA = a === b ? termsB : covarianceTerms(a)
  const { rho, I, rhoL, IL, rhoR, IR } = state
  for (const g of diags) {
    const start = g >= 0 ? 0 : -g
    const stop = Math.min(lA, lB - g)
    let cov = 0
    for (let i = start; i < stop; i++) {
      const j = i + g
      if (i === start) cov = windowCovariance(a, b, i, j)
      else
        cov +=
          constant *
          ((termsB.entering[j] as number) * (termsA.entering[i] as number) -
            (termsB.leaving[j] as number) * (termsA.leaving[i] as number))
      if (b.isFinite[j] !== 1 || a.isFinite[i] !== 1) continue
      let pearson: number
      if (b.isConstant[j] === 1 && a.isConstant[i] === 1) pearson = 1
      else if (b.isConstant[j] === 1 || a.isConstant[i] === 1) pearson = 0.5
      else pearson = Math.min(1, cov * (b.sigmaInverse[j] as number) * (a.sigmaInverse[i] as number))
      if (pearson > (rho[i * k] as number)) insertLeft(rho, I, i * k, k, pearson, j)
      if (selfJoin) {
        if (pearson > (rho[j * k] as number)) insertLeft(rho, I, j * k, k, pearson, i)
        if (i < j) {
          if (pearson > (rhoL[j] as number)) {
            rhoL[j] = pearson
            IL[j] = i
          }
          if (pearson > (rhoR[i] as number)) {
            rhoR[i] = pearson
            IR[i] = j
          }
        }
      }
    }
  }
}

/** Convert correlations to distances sqrt(|2 m (1 - rho)|) with STUMPY's 1e-14 floor, rows ascending in distance. */
export function profileFromCorrelations(
  state: CorrelationState,
  m: number,
  k: number,
  exclusion: number,
): MatrixProfile {
  const l = state.rhoL.length
  const dist = (r: number): number => {
    const p = Math.abs(2 * m * (1 - r))
    return Math.sqrt(p < 1e-14 ? 0 : p)
  }
  const P = new Float64Array(l * k)
  const I = new Int32Array(l * k)
  for (let i = 0; i < l; i++) {
    for (let q = 0; q < k; q++) {
      P[i * k + q] = dist(state.rho[i * k + k - 1 - q] ?? Number.NEGATIVE_INFINITY)
      I[i * k + q] = state.I[i * k + k - 1 - q] ?? -1
    }
  }
  const PL = new Float64Array(l)
  const PR = new Float64Array(l)
  for (let i = 0; i < l; i++) {
    PL[i] = dist(state.rhoL[i] as number)
    PR[i] = dist(state.rhoR[i] as number)
  }
  return { m, k, exclusion, P, I, PL, IL: Int32Array.from(state.IL), PR, IR: Int32Array.from(state.IR) }
}

/** Distance state of the non-normalised kernel. */
export interface DistanceState {
  readonly P: Float64Array
  readonly I: Int32Array
  readonly PL: Float64Array
  readonly IL: Int32Array
  readonly PR: Float64Array
  readonly IR: Int32Array
}

/** A fresh distance state (p-norms raised to the p-th power while accumulating). */
export function distanceState(l: number, k: number): DistanceState {
  return {
    P: new Float64Array(l * k).fill(Number.POSITIVE_INFINITY),
    I: new Int32Array(l * k).fill(-1),
    PL: new Float64Array(l).fill(Number.POSITIVE_INFINITY),
    IL: new Int32Array(l).fill(-1),
    PR: new Float64Array(l).fill(Number.POSITIVE_INFINITY),
    IR: new Int32Array(l).fill(-1),
  }
}

/** STUMPY's non-normalised diagonal kernel (aamp): the p-th power of the p-norm updated in O(1) along diagonals. */
export function pNormDiagonals(
  a: { readonly t: Float64Array; readonly isFinite: Uint8Array },
  b: { readonly t: Float64Array; readonly isFinite: Uint8Array },
  m: number,
  diags: readonly number[],
  state: DistanceState,
  k: number,
  selfJoin: boolean,
  p: number,
): void {
  const lA = a.t.length - m + 1
  const lB = b.t.length - m + 1
  const { P, I, PL, IL, PR, IR } = state
  for (const g of diags) {
    const start = g >= 0 ? 0 : -g
    const stop = Math.min(lA, lB - g)
    let pnorm = 0
    for (let i = start; i < stop; i++) {
      const j = i + g
      if (i === 0 || j === 0) {
        let s = 0
        for (let q = 0; q < m; q++) s += Math.abs((b.t[j + q] ?? 0) - (a.t[i + q] ?? 0)) ** p
        pnorm = s
      } else
        pnorm = Math.abs(
          pnorm -
            Math.abs((b.t[j - 1] ?? 0) - (a.t[i - 1] ?? 0)) ** p +
            Math.abs((b.t[j + m - 1] ?? 0) - (a.t[i + m - 1] ?? 0)) ** p,
        )
      if (pnorm < 1e-14) pnorm = 0
      if (a.isFinite[i] !== 1 || b.isFinite[j] !== 1) continue
      if (pnorm < (P[i * k + k - 1] ?? 0)) insertRight(P, I, i * k, k, pnorm, j)
      if (selfJoin) {
        if (pnorm < (P[j * k + k - 1] ?? 0)) insertRight(P, I, j * k, k, pnorm, i)
        if (i < j) {
          if (pnorm < (PL[j] ?? 0)) {
            PL[j] = pnorm
            IL[j] = i
          }
          if (pnorm < (PR[i] ?? 0)) {
            PR[i] = pnorm
            IR[i] = j
          }
        }
      }
    }
  }
}

/** Distances from accumulated p-th powers. */
export function profileFromPNorms(
  state: DistanceState,
  m: number,
  k: number,
  exclusion: number,
  p: number,
): MatrixProfile {
  const root = (v: number): number => v ** (1 / p)
  return {
    m,
    k,
    exclusion,
    P: Float64Array.from(state.P, root),
    I: Int32Array.from(state.I),
    PL: Float64Array.from(state.PL, root),
    IL: Int32Array.from(state.IL),
    PR: Float64Array.from(state.PR, root),
    IR: Int32Array.from(state.IR),
  }
}

/** Check a series is long enough for a self-join with the exclusion zone (STUMPY's check_window_size with n). */
export function checkSelfJoin(m: number, n: number): number {
  checkWindow(m, n)
  const zone = exclusionZone(m)
  if (Math.floor((n - m + 1) / 2) <= zone)
    throw new OmaiError('value', `the series (length ${n}) is too short for a self-join with window ${m}`)
  return zone
}
