// The Sylvester, continuous Lyapunov and discrete Lyapunov (Stein) solvers by the Bartels-Stewart method (numerics efficiency
// review, NE-10; `_sylvester.ts`, `_sylvester-kernels.ts`). Values are checked against the dense Kronecker system the equations
// were first solved by (an independent route: a dense LU of an mn x mn matrix) and, for the larger sizes with complex
// eigenvalues, against scipy in `more.golden.test.ts`; the rules against finite differences to second order (checkPrimitive)
// and against the derivatives of the Kronecker form.
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, vmap } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import {
  add,
  eye,
  kron,
  matmul,
  mul,
  reshape,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import * as L from './index.ts'

const mT = (x: Value): Value => swapaxes(x, -1, -2)

/** A random matrix of standard normals, shifted by `shift` times the identity (square only). */
function random(seed: number, m: number, n: number, shift = 0): Tensor {
  const x = normal(key(seed), [m, n]) as Tensor
  return shift === 0 ? x : (add(x, mul(eye(m, n), shift)) as Tensor)
}

/** The Sylvester equation through its Kronecker form: (A kron I + I kron B^T) vec(X) = vec(Q). */
function kroneckerSylvester(a: Value, b: Value, q: Value): Value {
  const m = a.shape[0] ?? 0
  const n = b.shape[0] ?? 0
  const system = add(kron(a, eye(n)), kron(eye(m), mT(b)))
  return reshape(L.solve(system, reshape(q, [m * n])), [m, n])
}

/** The Stein equation through its Kronecker form: (I - A kron A) vec(X) = vec(Q). */
function kroneckerStein(a: Value, q: Value): Value {
  const n = a.shape[0] ?? 0
  return reshape(L.solve(sub(eye(n * n), kron(a, a)), reshape(q, [n * n])), [n, n])
}

/** Largest |x - y| / (1 + |y|). */
function gap(x: Value, y: Value): number {
  const a = toFlat(x)
  const b = toFlat(y)
  let worst = 0
  for (const [i, v] of a.entries()) worst = Math.max(worst, Math.abs(v - (b[i] ?? 0)) / (1 + Math.abs(b[i] ?? 0)))
  return worst
}

const sizes: readonly (readonly [number, number])[] = [
  [1, 1],
  [1, 3],
  [3, 1],
  [2, 2],
  [4, 3],
  [5, 5],
  [7, 4],
  [8, 8],
]

describe('solveSylvester', () => {
  it.each(sizes)('matches the Kronecker system for A %i x %i and B %i x %i (real and complex eigenvalues)', (m, n) => {
    // A is shifted into the left half-plane, B left as it is: A and -B stay apart.
    const a = random(10 * m + n, m, m, -4)
    const b = random(100 + 10 * n + m, n, n)
    const q = random(200 + m * n, m, n)
    const x = L.solveSylvester(a, b, q)
    expect(x.shape).toEqual([m, n])
    expect(gap(x, kroneckerSylvester(a, b, q))).toBeLessThan(1e-11)
  })

  it('uses the 2 x 2 blocks of the Schur forms: rotations have complex eigenvalues', () => {
    const rotation = tensor([
      [1, -3, 0, 0],
      [3, 1, 0, 0],
      [0.5, 0, 2, -1],
      [0, 0.2, 1, 2],
    ])
    expect(Math.abs(toFlat(L.schur(rotation).t)[4] ?? 0)).toBeGreaterThan(0)
    const b = tensor([
      [-5, -2],
      [2, -5],
    ])
    const q = random(5, 4, 2)
    expect(gap(L.solveSylvester(rotation, b, q), kroneckerSylvester(rotation, b, q))).toBeLessThan(1e-11)
  })

  it('leaves a residual at rounding for a 60 x 60 problem (the Kronecker system would be 3600 x 3600)', () => {
    const a = random(1, 60, 60, -9)
    const b = random(2, 60, 60)
    const q = random(3, 60, 60)
    const x = L.solveSylvester(a, b, q)
    const residual = toFlat(sub(add(matmul(a, x), matmul(x, b)), q))
    expect(Math.max(...residual.map(Math.abs))).toBeLessThan(1e-11)
  })

  it('solves a batch with one equation per member, broadcasting a shared matrix', () => {
    const a = random(21, 3, 3, -4)
    const b1 = random(22, 2, 2)
    const b2 = random(23, 2, 2)
    const q = random(24, 3, 2)
    const batched = L.solveSylvester(a, stack([b1, b2]), q)
    expect(batched.shape).toEqual([2, 3, 2])
    const both = toFlat(batched)
    expect(gap(tensor(both.slice(0, 6)), reshape(L.solveSylvester(a, b1, q), [6]))).toBeLessThan(1e-13)
    expect(gap(tensor(both.slice(6)), reshape(L.solveSylvester(a, b2, q), [6]))).toBeLessThan(1e-13)
  })

  it('throws when A and -B have an eigenvalue in common, and names the function', () => {
    expect(() => L.solveSylvester([[1]], [[-1]], [[1]])).toThrow(/solveSylvester: matrix is singular/)
    expect(() =>
      L.solveSylvester(
        [
          [1, 0],
          [0, 2],
        ],
        [[-2]],
        [[1], [1]],
      ),
    ).toThrow(OmaiError)
    expect(() => L.solveSylvester([[1]], [[Number.NaN]], [[1]])).toThrow(/non-finite/)
  })

  it('rejects a right-hand side of the wrong shape', () => {
    expect(() =>
      L.solveSylvester(
        [
          [1, 0],
          [0, 1],
        ],
        [[1]],
        [[1, 2]],
      ),
    ).toThrow(/must be 2 x 1/)
  })

  it('keeps the dtype of float32 inputs and solves empty matrices', () => {
    const f32 = L.solveSylvester(
      tensor([[-2]], { dtype: 'float32' }),
      tensor([[1]], { dtype: 'float32' }),
      tensor([[3]], { dtype: 'float32' }),
    )
    expect((f32 as Tensor).dtype).toBe('float32')
    expect(toFlat(f32)[0]).toBeCloseTo(-3, 6)
    expect(L.solveSylvester(tensor([[1]]), tensor([[1]]), tensor([[1]])).shape).toEqual([1, 1])
  })
})

describe('solveContinuousLyapunov', () => {
  it.each([1, 2, 3, 5, 8])('matches the Kronecker system for a %i x %i matrix', (n) => {
    const a = random(300 + n, n, n, -4)
    const q = random(400 + n, n, n)
    expect(gap(L.solveContinuousLyapunov(a, q), kroneckerSylvester(a, mT(a), q))).toBeLessThan(1e-11)
  })

  it('has a symmetric solution for a symmetric right-hand side', () => {
    const a = random(31, 6, 6, -5)
    const q0 = random(32, 6, 6)
    const q = add(q0, mT(q0))
    const x = L.solveContinuousLyapunov(a, q)
    expect(gap(x, mT(x))).toBeLessThan(1e-12)
  })

  it('throws when two eigenvalues sum to zero', () => {
    expect(() =>
      L.solveContinuousLyapunov(
        [
          [1, 0],
          [0, -1],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ),
    ).toThrow(/solveContinuousLyapunov: matrix is singular/)
  })
})

describe('solveDiscreteLyapunov', () => {
  it.each([1, 2, 3, 5, 8])('matches the Kronecker system for a %i x %i matrix', (n) => {
    const a = mul(random(500 + n, n, n), 0.3)
    const q = random(600 + n, n, n)
    expect(gap(L.solveDiscreteLyapunov(a, q), kroneckerStein(a, q))).toBeLessThan(1e-11)
  })

  it('handles eigenvalues outside the unit disc when no product is 1', () => {
    const a = mul(random(41, 5, 5), 1.5)
    const q = random(42, 5, 5)
    expect(gap(L.solveDiscreteLyapunov(a, q), kroneckerStein(a, q))).toBeLessThan(1e-9)
  })

  it('throws when a product of two eigenvalues is 1', () => {
    expect(() => L.solveDiscreteLyapunov([[1]], [[1]])).toThrow(/solveDiscreteLyapunov: matrix is singular/)
    expect(() =>
      L.solveDiscreteLyapunov(
        [
          [2, 0],
          [0, 0.5],
        ],
        [
          [1, 0],
          [0, 1],
        ],
      ),
    ).toThrow(/singular/)
  })
})

describe('the derivative rules', () => {
  const a = random(51, 3, 3, -4)
  const b = random(52, 2, 2)
  const q = random(53, 3, 2)
  const weights = random(54, 3, 2)
  const spdish = add(matmul(random(55, 3, 3), mT(random(55, 3, 3))), mul(eye(3), 2))
  const contraction = mul(random(56, 3, 3), 0.3)

  it('solveSylvester is conformant to second order in all three arguments', () => {
    const report = checkPrimitive((x, y, z) => L.solveSylvester(x as Value, y as Value, z as Value), [a, b, q], {
      rtol: 1e-5,
      atol: 1e-7,
      order: 2,
    })
    expect(report.failures).toEqual([])
  })

  it('solveContinuousLyapunov and solveDiscreteLyapunov are conformant to second order', () => {
    expect(
      checkPrimitive((x, z) => L.solveContinuousLyapunov(x as Value, z as Value), [a, spdish], {
        rtol: 1e-5,
        atol: 1e-7,
        order: 2,
      }).failures,
    ).toEqual([])
    expect(
      checkPrimitive((x, z) => L.solveDiscreteLyapunov(x as Value, z as Value), [contraction, spdish], {
        rtol: 1e-5,
        atol: 1e-7,
        order: 2,
      }).failures,
    ).toEqual([])
  })

  it('the gradients are those of the Kronecker form', () => {
    const triple = (f: (x: Value, y: Value, z: Value) => Value) => (p: Value[]) =>
      sum(mul(f(p[0] as Value, p[1] as Value, p[2] as Value), weights))
    const viaSchur = grad(triple(L.solveSylvester))([a, b, q])
    const viaKron = grad(triple(kroneckerSylvester))([a, b, q])
    for (const i of [0, 1, 2]) expect(gap(viaSchur[i] as Value, viaKron[i] as Value)).toBeLessThan(1e-9)
    const w3 = random(57, 3, 3)
    const lyap = grad((x: Value) => sum(mul(L.solveContinuousLyapunov(x, spdish), w3)))(a)
    const lyapKron = grad((x: Value) => sum(mul(kroneckerSylvester(x, mT(x), spdish), w3)))(a)
    expect(gap(lyap as Value, lyapKron as Value)).toBeLessThan(1e-9)
    const pair = (f: (x: Value, z: Value) => Value) => (p: Value[]) => sum(mul(f(p[0] as Value, p[1] as Value), w3))
    const stein = grad(pair(L.solveDiscreteLyapunov))([contraction, spdish])
    const steinKron = grad(pair(kroneckerStein))([contraction, spdish])
    for (const i of [0, 1]) expect(gap(stein[i] as Value, steinKron[i] as Value)).toBeLessThan(1e-9)
  })

  it('runs under vmap, one equation per member', () => {
    const qs = stack([q, mul(q, 2), mul(q, -1)])
    const mapped = vmap((z: Value) => L.solveSylvester(a, b, z))(qs)
    const direct = L.solveSylvester(a, b, qs)
    expect(gap(mapped as Value, direct)).toBeLessThan(1e-13)
    // The equation is linear in Q.
    const one = L.solveSylvester(a, b, q)
    expect(gap(mapped as Value, stack([one, mul(one, 2), mul(one, -1)]))).toBeLessThan(1e-12)
  })
})
