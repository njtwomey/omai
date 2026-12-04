// The Sylvester and Stein (discrete Lyapunov) equations as primitives that take the real Schur forms of their matrices (the
// Bartels-Stewart method, numerics efficiency review NE-10). Each takes the matrices, their right-hand side and the Schur
// forms of `stopGradient` of the matrices; the value is computed from the forms, and the derivative rules are the same
// equation solved with the transposed operator on the same forms, so a backward pass never takes another Schur
// decomposition and the rules stay differentiable to any order. The forms take no cotangent: they are the forms of the
// matrices, whose dependence the rules of the matrices carry.
import { OmaiError } from '../../base/index.ts'
import {
  add,
  arg,
  batchLeading,
  bind,
  bind1,
  definePrimitive,
  type FloatDType,
  type MaybeZero,
  matmulPrimitive,
  neg,
  type Primitive,
  stopGradient,
  sub,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'
import { assemble, matrixViews, squareSize } from './_matrix.ts'
import { schurKernel } from './_schur.ts'
import { steinSchurKernel, sylvesterSchurKernel } from './_sylvester-kernels.ts'

/** Throw `shape` unless A is m x m, B is n x n and Q is m x n (the leading axes are left to the batch). */
function requireSylvesterShapes(
  name: string,
  a: readonly number[],
  b: readonly number[],
  q: readonly number[],
): [number, number] {
  const m = squareSize(a, name)
  const n = squareSize(b, name)
  if ((q[q.length - 2] ?? 0) !== m || (q[q.length - 1] ?? 0) !== n)
    throw new OmaiError('shape', `${name}: Q must be ${m} x ${n} to match A and B`)
  return [m, n]
}

/** A x, or A^T x, op(A) read without a transposed copy: the product of two matrices with the flags of `matmulPrimitive`. */
function product(a: Value, b: Value, transA: boolean, transB: boolean): Value {
  return bind1(matmulPrimitive, [a, b], transA || transB ? { transA, transB } : null)
}

// ---------------------------------------------------------------------------------------------------------------------
// The Schur forms

/** The routine named by a non-finite entry of the matrix. */
interface SchurParams {
  readonly name: string
}

/**
 * The real Schur form A = Z T Z^T of each matrix (`schurKernel`) as two float64 tensors `[..., n, n]`, T quasi-upper-triangular and
 * Z orthogonal. It has no derivative rules: it is applied to `stopGradient(A)` only.
 */
const schurFormsPrimitive: Primitive<SchurParams> = definePrimitive<SchurParams>({
  name: 'schurForms',
  abstractEval: (xs) => {
    const a = arg(xs, 0)
    return [
      { shape: a.shape, dtype: 'float64' },
      { shape: a.shape, dtype: 'float64' },
    ]
  },
  impl: ([a], { name }) => {
    const av = a as NonNullable<typeof a>
    const n = squareSize(av.shape, name)
    const batch = av.shape.slice(0, -2)
    const forms = n === 0 ? [] : matrixViews(av, name).map((m) => schurKernel(m, n))
    return [
      assemble(
        av,
        'float64',
        batch,
        [n, n],
        forms.map((f) => f.t),
      ),
      assemble(
        av,
        'float64',
        batch,
        [n, n],
        forms.map((f) => f.z),
      ),
    ]
  },
  batch: (xs, ds, p, n) => batchLeading(schurFormsPrimitive, xs, ds, p, n),
})

/** The real Schur form (T, Z) of a matrix, computed without a derivative; a non-finite entry throws `value` naming `name`. */
export function schurFormsOf(a: Value, name: string): [Value, Value] {
  return bind(schurFormsPrimitive, [stopGradient(a)], { name }) as [Value, Value]
}

// ---------------------------------------------------------------------------------------------------------------------
// Sylvester

interface SylvesterParams {
  /** Solve with the transposes: A^T X + X B^T = Q. */
  readonly transpose: boolean
  /** The function reported in an error. */
  readonly name: string
}

/**
 * X with op(A) X + X op(B) = Q, op the transpose when `transpose` is set: inputs (A, B, Q, T_A, Z_A, T_B, Z_B), the last four the
 * real Schur forms of A and B, all with one batch shape.
 */
const sylvesterPrimitive: Primitive<SylvesterParams> = definePrimitive<SylvesterParams>({
  name: 'sylvesterFactored',
  abstractEval: (xs, { name }) => {
    requireSylvesterShapes(name, arg(xs, 0).shape, arg(xs, 1).shape, arg(xs, 2).shape)
    return [arg(xs, 2)]
  },
  impl: ([a, b, q, ta, za, tb, zb], { transpose, name }) => {
    const qv = q as NonNullable<typeof q>
    const [m, n] = requireSylvesterShapes(name, (a as Tensor).shape, (b as Tensor).shape, qv.shape)
    const batch = qv.shape.slice(0, -2)
    const dtype = qv.dtype as FloatDType
    if (m === 0 || n === 0) return [assemble(qv, dtype, batch, [m, n], [])]
    const qs = matrixViews(qv, name)
    const tas = matrixViews(ta as Tensor)
    const zas = matrixViews(za as Tensor)
    const tbs = matrixViews(tb as Tensor)
    const zbs = matrixViews(zb as Tensor)
    const parts = qs.map((qm, i) =>
      sylvesterSchurKernel(
        tas[i] as Float64Array,
        zas[i] as Float64Array,
        tbs[i] as Float64Array,
        zbs[i] as Float64Array,
        qm,
        m,
        n,
        transpose,
        name,
      ),
    )
    return [assemble(qv, dtype, batch, [m, n], parts)]
  },
  // op(A) X + X op(B) = Q: op(A) dX + dX op(B) = dQ - op(dA) X - X op(dB), the same equation on the same forms.
  jvp: ([a, b, , ta, za, tb, zb], [da, db, dq], p, [x]) => {
    const xv = x as Value
    let rhs: MaybeZero = dq ?? null
    if (da !== null && da !== undefined) {
      const term = product(da, xv, p.transpose, false)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    if (db !== null && db !== undefined) {
      const term = product(xv, db, false, p.transpose)
      rhs = rhs === null ? neg(term) : sub(rhs, term)
    }
    if (rhs === null) return [null]
    return [
      bind1(sylvesterPrimitive, [a as Value, b as Value, rhs, ta as Value, za as Value, tb as Value, zb as Value], p),
    ]
  },
  // The adjoint of X -> op(A) X + X op(B) is the same map with the transposes undone: Z solves the equation with the other
  // flag, and Q-bar = Z, A-bar = -Z X^T (X Z^T when transposed), B-bar = -X^T Z (Z^T X when transposed). An input that needs no
  // cotangent gets none.
  vjp: ([g], [a, b, , ta, za, tb, zb], p, [x], needs) => {
    if (g === null || g === undefined) return [null, null, null, null, null, null, null]
    const xv = x as Value
    const z = bind1(
      sylvesterPrimitive,
      [a as Value, b as Value, g, ta as Value, za as Value, tb as Value, zb as Value],
      { transpose: !p.transpose, name: p.name },
    )
    const ga =
      needs?.[0] === false ? null : neg(p.transpose ? product(xv, z, false, true) : product(z, xv, false, true))
    const gb =
      needs?.[1] === false ? null : neg(p.transpose ? product(z, xv, true, false) : product(xv, z, true, false))
    return [ga, gb, needs?.[2] === false ? null : z, null, null, null, null]
  },
  batch: (xs, ds, p, n) => batchLeading(sylvesterPrimitive, xs, ds, p, n),
  describe: (p) => (p.transpose ? 'transposed' : ''),
})

/**
 * X with op(A) X + X op(B) = Q from the Schur forms of A and B (`schurFormsOf`): the arguments are matrices `[..., m, m]`,
 * `[..., n, n]` and `[..., m, n]` with one batch shape and the four forms.
 */
export function sylvesterFactored(
  a: Value,
  b: Value,
  q: Value,
  forms: { readonly ta: Value; readonly za: Value; readonly tb: Value; readonly zb: Value },
  transpose: boolean,
  name: string,
): Value {
  return bind1(sylvesterPrimitive, [a, b, q, forms.ta, forms.za, forms.tb, forms.zb], { transpose, name })
}

// ---------------------------------------------------------------------------------------------------------------------
// Stein

/**
 * X with X - op(A) X op(A)^T = Q, op the transpose when `transpose` is set (the discrete Lyapunov equation A X A^T - X + Q = 0):
 * inputs (A, Q, T, Z), the last two the real Schur form of A.
 */
const steinPrimitive: Primitive<SylvesterParams> = definePrimitive<SylvesterParams>({
  name: 'steinFactored',
  abstractEval: (xs, { name }) => {
    requireSylvesterShapes(name, arg(xs, 0).shape, arg(xs, 0).shape, arg(xs, 1).shape)
    return [arg(xs, 1)]
  },
  impl: ([a, q, ta, za], { transpose, name }) => {
    const qv = q as NonNullable<typeof q>
    const [n] = requireSylvesterShapes(name, (a as Tensor).shape, (a as Tensor).shape, qv.shape)
    const batch = qv.shape.slice(0, -2)
    const dtype = qv.dtype as FloatDType
    if (n === 0) return [assemble(qv, dtype, batch, [n, n], [])]
    const qs = matrixViews(qv, name)
    const tas = matrixViews(ta as Tensor)
    const zas = matrixViews(za as Tensor)
    const parts = qs.map((qm, i) =>
      steinSchurKernel(tas[i] as Float64Array, zas[i] as Float64Array, qm, n, transpose, name),
    )
    return [assemble(qv, dtype, batch, [n, n], parts)]
  },
  // dX - C dX C^T = dQ + dC X C^T + C X dC^T for C = op(A), dC = op(dA): the same equation on the same form.
  jvp: ([a, , ta, za], [da, dq], p, [x]) => {
    const av = a as Value
    const xv = x as Value
    let rhs: MaybeZero = dq ?? null
    if (da !== null && da !== undefined) {
      const left = product(product(da, xv, p.transpose, false), av, false, !p.transpose)
      const right = product(product(av, xv, p.transpose, false), da, false, !p.transpose)
      const both = add(left, right)
      rhs = rhs === null ? both : add(rhs, both)
    }
    if (rhs === null) return [null]
    return [bind1(steinPrimitive, [av, rhs, ta as Value, za as Value], p)]
  },
  // The adjoint of X -> X - C X C^T is Z -> Z - C^T Z C, the equation with the other flag: Q-bar = Z, and the cotangent of C is
  // Z C X^T + Z^T C X, that of A its transpose when C = A^T.
  vjp: ([g], [a, , ta, za], p, [x], needs) => {
    if (g === null || g === undefined) return [null, null, null, null]
    const av = a as Value
    const xv = x as Value
    const z = bind1(steinPrimitive, [av, g, ta as Value, za as Value], { transpose: !p.transpose, name: p.name })
    let ga: Value | null = null
    if (needs?.[0] !== false)
      ga = p.transpose
        ? add(
            product(product(xv, av, false, false), z, false, true),
            product(product(xv, av, true, false), z, false, false),
          )
        : add(
            product(product(z, av, false, false), xv, false, true),
            product(product(z, av, true, false), xv, false, false),
          )
    return [ga, needs?.[1] === false ? null : z, null, null]
  },
  batch: (xs, ds, p, n) => batchLeading(steinPrimitive, xs, ds, p, n),
  describe: (p) => (p.transpose ? 'transposed' : ''),
})

/** X with X - op(A) X op(A)^T = Q from the Schur form (T, Z) of A (`schurFormsOf`), batches already brought together. */
export function steinFactored(a: Value, q: Value, t: Value, z: Value, transpose: boolean, name: string): Value {
  return bind1(steinPrimitive, [a, q, t, z], { transpose, name })
}
