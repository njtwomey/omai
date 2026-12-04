// The kernels of the Bartels-Stewart method for the Sylvester equation A X + X B = Q and the Stein equation (the discrete
// Lyapunov equation) X - A X A^T = Q: the transformation of the right-hand side by the orthogonal factors of the real Schur
// forms, the substitution over the diagonal blocks (1 x 1 or 2 x 2) of the quasi-triangular forms, and the transformation
// back. O(m^3 + n^3) time and O(m n) memory, where the Kronecker system the equations were first solved by takes O(m^3 n^3)
// time and O(m^2 n^2) memory (numerics efficiency review, NE-10). Plain row-major arrays; the primitives are in
// `_sylvester.ts`.
import { OmaiError } from '../../base/index.ts'
import { dgemm } from './blas.ts'

/** The first index of each diagonal block of a quasi-upper-triangular matrix (a block of two where the subdiagonal entry is not zero), then n. */
export function blockStarts(t: Float64Array, n: number): Int32Array {
  const starts = new Int32Array(n + 1)
  let count = 0
  let i = 0
  while (i < n) {
    starts[count] = i
    count += 1
    i += i + 1 < n && (t[(i + 1) * n + i] ?? 0) !== 0 ? 2 : 1
  }
  starts[count] = n
  return starts.subarray(0, count + 1)
}

/** The largest magnitude among the entries. */
function largest(x: Float64Array): number {
  let big = 0
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i] ?? 0)
    if (a > big) big = a
  }
  return big
}

/**
 * Solve the small dense system a x = b of size at most 4 by Gaussian elimination with complete pivoting (the way LAPACK's
 * `dlasy2` solves the blocks of a quasi-triangular Sylvester equation), writing x into `b`. `a` is destroyed. A pivot of magnitude
 * at most `smin` (or not a number) means the equation has no unique solution: it throws `value`.
 */
function solveSmall(
  a: Float64Array,
  b: Float64Array,
  size: number,
  smin: number,
  perm: Int32Array,
  fail: () => never,
): void {
  for (let i = 0; i < size; i++) perm[i] = i
  for (let k = 0; k < size; k++) {
    let big = -1
    let pi = k
    let pj = k
    for (let i = k; i < size; i++)
      for (let j = k; j < size; j++) {
        const v = Math.abs(a[i * size + j] ?? 0)
        if (v > big) {
          big = v
          pi = i
          pj = j
        }
      }
    if (!(big > smin)) fail()
    if (pi !== k) {
      for (let j = 0; j < size; j++) {
        const tmp = a[k * size + j] ?? 0
        a[k * size + j] = a[pi * size + j] ?? 0
        a[pi * size + j] = tmp
      }
      const tb = b[k] ?? 0
      b[k] = b[pi] ?? 0
      b[pi] = tb
    }
    if (pj !== k) {
      for (let i = 0; i < size; i++) {
        const tmp = a[i * size + k] ?? 0
        a[i * size + k] = a[i * size + pj] ?? 0
        a[i * size + pj] = tmp
      }
      const tp = perm[k] ?? 0
      perm[k] = perm[pj] ?? 0
      perm[pj] = tp
    }
    const pivot = a[k * size + k] ?? 1
    for (let i = k + 1; i < size; i++) {
      const factor = (a[i * size + k] ?? 0) / pivot
      if (factor === 0) continue
      for (let j = k + 1; j < size; j++) a[i * size + j] = (a[i * size + j] ?? 0) - factor * (a[k * size + j] ?? 0)
      b[i] = (b[i] ?? 0) - factor * (b[k] ?? 0)
    }
  }
  // Back substitution in the permuted order, then the columns put back.
  for (let k = size - 1; k >= 0; k--) {
    let s = b[k] ?? 0
    for (let j = k + 1; j < size; j++) s -= (a[k * size + j] ?? 0) * (b[j] ?? 0)
    b[k] = s / (a[k * size + k] ?? 1)
  }
  const x = a.subarray(0, size)
  for (let k = 0; k < size; k++) x[perm[k] ?? 0] = b[k] ?? 0
  for (let k = 0; k < size; k++) b[k] = x[k] ?? 0
}

/**
 * Y with T Y + Y S = F for quasi-upper-triangular T (m x m) and S (n x n) and F (m x n), row-major: the substitution over
 * the blocks, column blocks of S from the left and row blocks of T from the bottom. Each block is a 1 x 1, 1 x 2, 2 x 1 or
 * 2 x 2 Sylvester equation, solved as a system of at most four unknowns. Throws `value` (`<name>: matrix is singular ...`)
 * when T and -S have an eigenvalue in common, to working precision: a block pivot of at most eps times the largest entry.
 */
export function sylvesterQuasiKernel(
  t: Float64Array,
  s: Float64Array,
  f: Float64Array,
  m: number,
  n: number,
  name: string,
): Float64Array {
  const y = f.slice()
  const rows = blockStarts(t, m)
  const columns = blockStarts(s, n)
  const smin = Number.EPSILON * Math.max(largest(t), largest(s))
  const fail = (): never => {
    throw new OmaiError('value', `${name}: matrix is singular (A and -B have a common or very close eigenvalue)`)
  }
  const small = new Float64Array(16)
  const rhs = new Float64Array(4)
  const perm = new Int32Array(4)
  for (let jb = 0; jb < columns.length - 1; jb++) {
    const js = columns[jb] ?? 0
    const je = columns[jb + 1] ?? 0
    const q = je - js
    // Move the columns already found to the right-hand side: F[:, J] - Y[:, :js] S[:js, J].
    if (js > 0)
      for (let i = 0; i < m; i++)
        for (let c = 0; c < q; c++) {
          let acc = 0
          for (let l = 0; l < js; l++) acc += (y[i * n + l] ?? 0) * (s[l * n + js + c] ?? 0)
          y[i * n + js + c] = (y[i * n + js + c] ?? 0) - acc
        }
    for (let ib = rows.length - 2; ib >= 0; ib--) {
      const is = rows[ib] ?? 0
      const ie = rows[ib + 1] ?? 0
      const p = ie - is
      // The rows below, whose Y is known: R = (F - Y S)[I, J] - T[I, ie:] Y[ie:, J].
      for (let c = 0; c < q; c++)
        for (let i = is; i < ie; i++) {
          let acc = 0
          for (let k = ie; k < m; k++) acc += (t[i * m + k] ?? 0) * (y[k * n + js + c] ?? 0)
          rhs[c * p + (i - is)] = (y[i * n + js + c] ?? 0) - acc
        }
      if (p === 1 && q === 1) {
        const pivot = (t[is * m + is] ?? 0) + (s[js * n + js] ?? 0)
        if (!(Math.abs(pivot) > smin)) fail()
        y[is * n + js] = (rhs[0] ?? 0) / pivot
        continue
      }
      // (I_q kron T_II + S_JJ^T kron I_p) vec(Y_IJ) = vec(R), the unknowns by columns.
      const size = p * q
      small.fill(0, 0, size * size)
      for (let c = 0; c < q; c++)
        for (let i = 0; i < p; i++) {
          const row = c * p + i
          for (let i2 = 0; i2 < p; i2++) small[row * size + c * p + i2] = t[(is + i) * m + is + i2] ?? 0
          for (let c2 = 0; c2 < q; c2++)
            small[row * size + c2 * p + i] = (small[row * size + c2 * p + i] ?? 0) + (s[(js + c2) * n + js + c] ?? 0)
        }
      solveSmall(small, rhs, size, smin, perm, fail)
      for (let c = 0; c < q; c++) for (let i = 0; i < p; i++) y[(is + i) * n + js + c] = rhs[c * p + i] ?? 0
    }
  }
  return y
}

/**
 * Y with Y - T Y T^T = F for a quasi-upper-triangular T (n x n) and F (n x n), row-major. The row blocks of Y from the bottom: the
 * rows below enter through Z = Y T^T (kept as they are found), the columns to the right of the block through the
 * row block itself, and each diagonal block is a small system (I - T_JJ kron T_II) vec(Y_IJ) = vec(R) of at most four unknowns.
 * Throws `value` when an eigenvalue product of T is 1 to working precision.
 */
export function steinQuasiKernel(t: Float64Array, f: Float64Array, n: number, name: string): Float64Array {
  const y = f.slice()
  const z = new Float64Array(n * n)
  const starts = blockStarts(t, n)
  const tmax = largest(t)
  const smin = Number.EPSILON * Math.max(1, tmax * tmax)
  const fail = (): never => {
    throw new OmaiError('value', `${name}: matrix is singular (an eigenvalue product of A is 1, or very close to 1)`)
  }
  const small = new Float64Array(16)
  const rhs = new Float64Array(4)
  const perm = new Int32Array(4)
  // The entries of T_II applied to a row block of two: scratch for T_II (Y[I, J+:] T[J, J+:]^T).
  const carry = new Float64Array(2 * 2)
  for (let ib = starts.length - 2; ib >= 0; ib--) {
    const is = starts[ib] ?? 0
    const ie = starts[ib + 1] ?? 0
    const p = ie - is
    // The rows below: Y[I, :] gets T[I, ie:] Z[ie:, :] added to its right-hand side.
    for (let i = is; i < ie; i++)
      for (let k = ie; k < n; k++) {
        const tik = t[i * n + k] ?? 0
        if (tik === 0) continue
        for (let j = 0; j < n; j++) y[i * n + j] = (y[i * n + j] ?? 0) + tik * (z[k * n + j] ?? 0)
      }
    for (let jb = starts.length - 2; jb >= 0; jb--) {
      const js = starts[jb] ?? 0
      const je = starts[jb + 1] ?? 0
      const q = je - js
      // W = Y[I, je:] T[J, je:]^T (p x q), the columns to the right of the block, already solved.
      for (let i = 0; i < p; i++)
        for (let c = 0; c < q; c++) {
          let acc = 0
          for (let l = je; l < n; l++) acc += (y[(is + i) * n + l] ?? 0) * (t[(js + c) * n + l] ?? 0)
          carry[i * 2 + c] = acc
        }
      // R = rhs + T_II W.
      for (let c = 0; c < q; c++)
        for (let i = 0; i < p; i++) {
          let acc = y[(is + i) * n + js + c] ?? 0
          for (let i2 = 0; i2 < p; i2++) acc += (t[(is + i) * n + is + i2] ?? 0) * (carry[i2 * 2 + c] ?? 0)
          rhs[c * p + i] = acc
        }
      if (p === 1 && q === 1) {
        const pivot = 1 - (t[is * n + is] ?? 0) * (t[js * n + js] ?? 0)
        if (!(Math.abs(pivot) > smin)) fail()
        y[is * n + js] = (rhs[0] ?? 0) / pivot
        continue
      }
      const size = p * q
      small.fill(0, 0, size * size)
      for (let c = 0; c < q; c++)
        for (let i = 0; i < p; i++) {
          const row = c * p + i
          small[row * size + row] = 1
          for (let c2 = 0; c2 < q; c2++)
            for (let i2 = 0; i2 < p; i2++)
              small[row * size + c2 * p + i2] =
                (small[row * size + c2 * p + i2] ?? 0) -
                (t[(js + c) * n + js + c2] ?? 0) * (t[(is + i) * n + is + i2] ?? 0)
        }
      solveSmall(small, rhs, size, smin, perm, fail)
      for (let c = 0; c < q; c++) for (let i = 0; i < p; i++) y[(is + i) * n + js + c] = rhs[c * p + i] ?? 0
    }
    // Z[I, :] = Y[I, :] T^T, for the block rows above.
    for (let i = is; i < ie; i++)
      for (let j = 0; j < n; j++) {
        let acc = 0
        for (let l = Math.max(0, j - 1); l < n; l++) acc += (y[i * n + l] ?? 0) * (t[j * n + l] ?? 0)
        z[i * n + j] = acc
      }
  }
  return y
}

/** P T^T P for the reversal P of the order: the quasi-upper-triangular form of the transpose of a quasi-upper-triangular T (n x n). */
export function reverseTranspose(t: Float64Array, n: number): Float64Array {
  const out = new Float64Array(n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = t[(n - 1 - j) * n + (n - 1 - i)] ?? 0
  return out
}

/** P F Q for the reversals P of the rows and Q of the columns of an m x n matrix. */
export function reverseBoth(f: Float64Array, m: number, n: number): Float64Array {
  const out = new Float64Array(m * n)
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out[i * n + j] = f[(m - 1 - i) * n + (n - 1 - j)] ?? 0
  return out
}

/**
 * X with op(A) X + X op(B) = Q from the real Schur forms A = U T U^T (m x m) and B = V S V^T (n x n), op the transpose when
 * `transpose` is set: Y = U^T X V solves T Y + Y S = U^T Q V, or with the transposes (quasi-lower-triangular forms, brought
 * to quasi-upper by reversing the order of the rows and columns) T^T Y + Y S^T = U^T Q V.
 */
export function sylvesterSchurKernel(
  ta: Float64Array,
  ua: Float64Array,
  tb: Float64Array,
  vb: Float64Array,
  q: Float64Array,
  m: number,
  n: number,
  transpose: boolean,
  name: string,
): Float64Array {
  const f = dgemm(dgemm(ua, q, m, m, n, { transposeA: true }), vb, m, n, n)
  const y = transpose
    ? reverseBoth(
        sylvesterQuasiKernel(reverseTranspose(ta, m), reverseTranspose(tb, n), reverseBoth(f, m, n), m, n, name),
        m,
        n,
      )
    : sylvesterQuasiKernel(ta, tb, f, m, n, name)
  return dgemm(dgemm(ua, y, m, m, n), vb, m, n, n, { transposeB: true })
}

/**
 * X with X - op(A) X op(A)^T = Q from the real Schur form A = U T U^T, op the transpose when `transpose` is set: Y = U^T X U
 * solves Y - T Y T^T = U^T Q U, or with the transposes Y - T^T Y T = U^T Q U, by the reversal of the order as in
 * {@link sylvesterSchurKernel}.
 */
export function steinSchurKernel(
  ta: Float64Array,
  ua: Float64Array,
  q: Float64Array,
  n: number,
  transpose: boolean,
  name: string,
): Float64Array {
  const f = dgemm(dgemm(ua, q, n, n, n, { transposeA: true }), ua, n, n, n)
  const y = transpose
    ? reverseBoth(steinQuasiKernel(reverseTranspose(ta, n), reverseBoth(f, n, n), n, name), n, n)
    : steinQuasiKernel(ta, f, n, name)
  return dgemm(dgemm(ua, y, n, n, n), ua, n, n, n, { transposeB: true })
}
