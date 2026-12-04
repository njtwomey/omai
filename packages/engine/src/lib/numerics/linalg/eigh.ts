/**
 * The symmetric eigendecomposition (numpy.linalg `eigh` and `eigvalsh`), by Householder tridiagonalisation and
 * implicit-shift QL or by the cyclic Jacobi method, with derivative rules through the eigengap matrix, and
 * `jacobiEigenSteps`, which records every Jacobi sweep for teaching.
 */

import {
  add,
  arg,
  batchLeading,
  bind,
  definePrimitive,
  div,
  expandDims,
  eye,
  type FloatDType,
  isTraced,
  matmul,
  mul,
  type Primitive,
  primalOf,
  promoteFloat,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
  where,
} from '../../tensor/index.ts'
import { eighKernel, eighQlKernel } from './_kernels.ts'
import {
  assemble,
  diagEmbed,
  diagPart,
  matrices,
  matrixViews,
  mT,
  namingNonFinite,
  requireSymmetric,
  squareSize,
  sym,
} from './_matrix.ts'
import { eighValuesKernel } from './_spectral.ts'

/**
 * F_ij = 1 / (w_j - w_i) off the diagonal and 0 on it (infinite for repeated eigenvalues, where V is not unique): the
 * matrix of the eigenvector derivative of a symmetric eigendecomposition.
 *
 * @param w - Eigenvalues `[..., n]`.
 * @returns The matrix `[..., n, n]`.
 * @example
 * ```ts
 * import { eigengapInverse } from 'omai-engine/numerics/linalg'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(eigengapInverse(tensor([1, 3]))) // => [[0, 0.5], [-0.5, 0]]
 * ```
 */
export function eigengapInverse(w: Value): Value {
  const n = w.shape[w.shape.length - 1] ?? 0
  const gaps = sub(expandDims(w, -2), expandDims(w, -1))
  const onDiagonal = eye(n)
  const safe = where(onDiagonal, 1, gaps)
  return where(onDiagonal, 0, div(1, safe))
}

/** The symmetric eigensolvers: tridiagonal reduction with implicit QL (default) or cyclic Jacobi. */
export type EighMethod = 'ql' | 'jacobi'

interface EighParams {
  readonly method: EighMethod
  readonly symmetrise: boolean
}

const eighPrimitive: Primitive<EighParams> = definePrimitive<EighParams>({
  name: 'eigh',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [{ shape: a.shape.slice(0, -1), dtype: a.dtype }, a]
  },
  impl: ([a], { method, symmetrise }) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, 'eigh')
    const batch = av.shape.slice(0, -2)
    // The kernels symmetrise into a copy of their own, so float64 data is read in place.
    const results = matrixViews(av, 'eigh').map((m) => {
      if (!symmetrise) requireSymmetric(m, n, 'eigh')
      return method === 'jacobi' ? eighKernel(m, n) : eighQlKernel(m, n)
    })
    const dtype = av.dtype as FloatDType
    return [
      assemble(
        av,
        dtype,
        batch,
        [n],
        results.map((r) => r.w),
      ),
      assemble(
        av,
        dtype,
        batch,
        [n, n],
        results.map((r) => r.v),
      ),
    ]
  },
  // With M = V^T sym(dA) V: dw = diag(M), dV = V (F o M).
  jvp: (_xs, [ta], _p, [w, v]) => {
    if (ta === null || ta === undefined) return [null, null]
    const vv = v as Value
    const m = matmul(matmul(mT(vv), sym(ta)), vv)
    return [diagPart(m), matmul(vv, mul(eigengapInverse(w as Value), m))]
  },
  // dA = sym(V (diag(dw) + F o (V^T dV)) V^T).
  vjp: ([gw, gv], _xs, _p, [w, v]) => {
    const vv = v as Value
    const hasW = gw !== null && gw !== undefined
    const hasV = gv !== null && gv !== undefined
    if (!hasW && !hasV) return [null]
    const fromV = hasV ? mul(eigengapInverse(w as Value), matmul(mT(vv), gv)) : undefined
    const fromW = hasW ? diagEmbed(gw) : undefined
    const inner = fromV === undefined ? (fromW as Value) : fromW === undefined ? fromV : add(fromW, fromV)
    return [sym(matmul(matmul(vv, inner), mT(vv)))]
  },
  // Factorisations and solves already map over leading batch axes.
  batch: (xs, ds, p, n) => batchLeading(eighPrimitive, xs, ds, p, n),
})

/** Result of {@link eigh}. */
export interface EighResult {
  /** Eigenvalues in ascending order `[..., n]`. */
  readonly eigenvalues: Value
  /** Orthonormal eigenvectors as columns `[..., n, n]`, each with its largest-magnitude entry positive. */
  readonly eigenvectors: Value
}

/**
 * Eigendecomposition of a symmetric matrix (numpy.linalg.eigh): by Householder reduction to
 * tridiagonal form and the implicit-shift QL algorithm (default), or by the cyclic Jacobi method. Eigenvector signs are
 * fixed (largest-magnitude entry positive), where LAPACK leaves them arbitrary.
 *
 * @param a - Symmetric matrix `[..., n, n]`.
 * @param options - The method, and `symmetrise` to decompose the symmetric part (A + A^T) / 2 of a matrix whose asymmetry exceeds 1e-2 of
 *   its largest entry, which is otherwise refused.
 * @returns `{ eigenvalues, eigenvectors }`, differentiable (eigenvectors only where eigenvalues are distinct).
 * @throws OmaiError with code `value` when the matrix is not symmetric to 1e-2 of its largest entry (without `symmetrise`).
 * @throws OmaiError with code `value` when the matrix has a NaN or infinite entry (a routine that decides rejects it at
 *   its boundary; elementwise operations propagate).
 * @throws OmaiError with code `convergence` when the implicit QL iteration of the default method needs more than 60
 *   sweeps for one eigenvalue (it does not happen on finite symmetric input in practice). The result is a bare value of
 *   a differentiable primitive, with no place for a status; `method: 'jacobi'` is the sibling with no such limit, and for
 *   a run that reports how it ended use `jacobiEigenSteps` or the traced `eigshAlgorithm`.
 * @concept linear-algebra
 * @index function Symmetric eigendecomposition with derivatives.
 * @example
 * ```ts
 * import { eigh } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(eigh([[2, 1], [1, 2]]).eigenvalues) // => [1, 3]
 * ```
 */
export function eigh(
  a: TensorLike,
  options: { readonly method?: EighMethod; readonly symmetrise?: boolean } = {},
): EighResult {
  const [av] = promoteFloat(a) as [Value]
  const [eigenvalues, eigenvectors] = bind(eighPrimitive, [av], {
    method: options.method ?? 'ql',
    symmetrise: options.symmetrise ?? false,
  }) as [Value, Value]
  return { eigenvalues, eigenvectors }
}

/**
 * Eigenvalues of a symmetric matrix, ascending (numpy.linalg.eigvalsh). A matrix that is not differentiated is reduced to
 * tridiagonal form and iterated without the eigenvectors (about a third of the time of `eigh`, the same eigenvalues to the
 * last bit); a traced one takes the full decomposition, whose rule differentiates it.
 *
 * @param a - Symmetric matrix `[..., n, n]`.
 * @returns The eigenvalues, differentiable (also at repeated eigenvalues, for symmetric functions of them).
 * @throws OmaiError with code `value` when the matrix has a NaN or infinite entry.
 * @example
 * ```ts
 * import { eigvalsh } from 'omai-engine/numerics/linalg'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(eigvalsh([[4, 0], [0, 1]])) // => [1, 4]
 * ```
 */
export function eigvalsh(a: TensorLike): Value {
  const [av] = promoteFloat(a) as [Value]
  return namingNonFinite('eigvalsh', () => (isTraced(av) ? eigh(av).eigenvalues : eigenvaluesOf(av as Tensor)))
}

/** The eigenvalues of a concrete symmetric matrix or batch, by the values-only kernel (the checks of `eigh`). */
function eigenvaluesOf(av: Tensor): Tensor {
  const n = squareSize(av.shape, 'eigh')
  const batch = av.shape.slice(0, -2)
  const values = matrixViews(av, 'eigh').map((m) => {
    requireSymmetric(m, n, 'eigh')
    return eighValuesKernel(m, n)
  })
  return assemble(av, av.dtype as FloatDType, batch, [n], values)
}

/** One sweep of the cyclic Jacobi method. */
export interface JacobiSweep {
  /** The off-diagonal Frobenius norm before the sweep (it falls quadratically near convergence). */
  readonly offDiagonalNorm: number
  /** The plane rotations (p, q, cos, sin) applied in the sweep. */
  readonly rotations: readonly { readonly p: number; readonly q: number; readonly c: number; readonly s: number }[]
}

/**
 * The cyclic Jacobi eigenvalue method with its step records: each sweep annihilates every off-diagonal entry in turn by a
 * plane rotation, and the off-diagonal norm decays (quadratically at the end). For figures and teaching; eigh gives the
 * same eigenpairs.
 *
 * @param a - Symmetric matrix `[n, n]`.
 * @returns The eigenpairs (ascending) and the sweeps.
 * @concept jacobi-eigenvalue
 * @example
 * ```ts
 * import { jacobiEigenSteps } from 'omai-engine/numerics/linalg'
 * jacobiEigenSteps([[2, 1], [1, 2]]).sweeps[0].rotations.length // => 1
 * ```
 */
export function jacobiEigenSteps(a: TensorLike): {
  readonly eigenvalues: number[]
  readonly eigenvectors: number[][]
  readonly sweeps: readonly JacobiSweep[]
} {
  const [av] = promoteFloat(a) as [Value]
  const n = squareSize(av.shape, 'jacobiEigenSteps')
  const sweeps: { offDiagonalNorm: number; rotations: { p: number; q: number; c: number; s: number }[] }[] = []
  const data = matrices(primalOf(av), 'jacobiEigenSteps')[0] ?? new Float64Array(0)
  const { w, v } = eighKernel(
    data,
    n,
    (p, q, c, s) => sweeps[sweeps.length - 1]?.rotations.push({ p, q, c, s }),
    (off) => sweeps.push({ offDiagonalNorm: off, rotations: [] }),
  )
  // The last record is the convergence check, with no rotations.
  return {
    eigenvalues: Array.from(w),
    eigenvectors: Array.from({ length: n }, (_, i) => Array.from(v.subarray(i * n, i * n + n))),
    sweeps,
  }
}
