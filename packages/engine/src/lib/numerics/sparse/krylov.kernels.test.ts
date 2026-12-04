// The products of the operators on plain arrays (`matvecKernel`, the CSR and dense kernels of `asOperator`) and what the Krylov
// solvers do with them (numerics efficiency review, NE-13): every product has the bits of the tensor product, a solver run with
// the kernels has the bits of one run through the tensor products (the iterates, the history and the iteration count), and the
// history of a state is its own: later steps do not change it.
import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { add, eye, matmul, mul, swapaxes, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as S from './index.ts'

/** The same bits, the sign of zero included. */
function expectSameBits(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
  expect(actual.length).toBe(expected.length)
  for (let i = 0; i < actual.length; i++)
    expect(Object.is(actual[i], expected[i]), `entry ${i}: ${actual[i]} against ${expected[i]}`).toBe(true)
}

const randomVector = (seed: number, n: number): Float64Array => Float64Array.from(toFlat(normal(key(seed), [n])))

/** A dense matrix with about a third of its entries zero. */
function sparseDense(seed: number, m: number, n: number): Tensor {
  const x = toFlat(normal(key(seed), [m, n]))
  const gate = toFlat(normal(key(seed + 1), [m, n]))
  return tensor(
    Array.from({ length: m }, (_, i) =>
      Array.from({ length: n }, (_, j) => ((gate[i * n + j] ?? 0) > 0.4 ? 0 : (x[i * n + j] ?? 0))),
    ),
  )
}

describe('the products on plain arrays have the bits of the tensor products', () => {
  it.each([
    [1, 1],
    [1, 7],
    [7, 1],
    [4, 4],
    [5, 9],
    [13, 6],
    [40, 40],
  ])('a dense %i x %i operator, A x and A^T x', (m, n) => {
    const a = sparseDense(m * 100 + n, m, n)
    const op = S.asOperator(a)
    const x = randomVector(1, n)
    const y = randomVector(2, m)
    expectSameBits(S.matvecKernel(op)(x), toFlat(op.matvec(tensor(Array.from(x)))))
    expectSameBits(S.matvecKernel(op, true)(y), toFlat(op.rmatvec?.(tensor(Array.from(y))) as Value))
  })

  it.each([
    [1, 1],
    [6, 6],
    [9, 5],
    [40, 40],
  ])('a CSR %i x %i operator, A x and A^T x', (m, n) => {
    const a = S.csr(sparseDense(m * 100 + n + 7, m, n))
    const op = S.asOperator(a)
    const x = randomVector(3, n)
    const y = randomVector(4, m)
    expectSameBits(S.matvecKernel(op)(x), toFlat(op.matvec(tensor(Array.from(x)))))
    expectSameBits(S.matvecKernel(op, true)(y), toFlat(op.rmatvec?.(tensor(Array.from(y))) as Value))
  })

  it('a CSR matrix with unsorted and repeated entries in a row: the transpose product is that of the transposed matrix', () => {
    // Row 0 stores columns 2, 0, 2 (the entry (0, 2) twice, out of order); row 1 stores columns 1, 0.
    const a = S.csr({
      indptr: [0, 3, 5],
      indices: [2, 0, 2, 1, 0],
      values: [0.1, 0.2, 0.3, 0.4, 0.5],
      shape: [2, 3],
    })
    const op = S.asOperator(a)
    const x = randomVector(5, 3)
    const y = randomVector(6, 2)
    expectSameBits(S.matvecKernel(op)(x), toFlat(op.matvec(tensor(Array.from(x)))))
    expectSameBits(S.matvecKernel(op, true)(y), toFlat(op.rmatvec?.(tensor(Array.from(y))) as Value))
  })

  it('float32 storage is read as the doubles it holds', () => {
    const a = tensor(
      [
        [0.1, 0.2],
        [0.3, 0.4],
      ],
      { dtype: 'float32' },
    )
    const op = S.asOperator(a)
    const x = Float64Array.from([1.5, -2.5])
    expectSameBits(S.matvecKernel(op)(x), toFlat(op.matvec(tensor([1.5, -2.5]))))
    const sparse = S.asOperator(S.csr(a))
    expectSameBits(S.matvecKernel(sparse)(x), toFlat(sparse.matvec(tensor([1.5, -2.5]))))
  })

  it('every product is a new array, and an operator without a kernel is copied once', () => {
    const op = S.asOperator([
      [2, 0],
      [0, 3],
    ])
    const x = Float64Array.from([1, 1])
    const first = S.matvecKernel(op)(x)
    const second = S.matvecKernel(op)(x)
    expect(first).not.toBe(second)
    // A user operator that returns a tensor over storage it keeps: writing into the product does not write into the storage.
    const kept = Float64Array.from([5, 6])
    const bare: S.LinearOperator = {
      shape: [2, 2],
      matvec: () => tensor(Array.from(kept)).backend.wrap('float64', [2], kept) as Value,
    }
    const product = S.matvecKernel(bare)(x)
    product[0] = 99
    expect(Array.from(kept)).toEqual([5, 6])
    expect(() => S.matvecKernel(bare, true)).toThrow(/no transpose product/)
  })
})

describe('a solver run on the kernels has the bits of a run on the tensor products', () => {
  const m = 30
  const g = normal(key(8), [m, m])
  const spd = add(matmul(g, swapaxes(g, 0, 1)), mul(eye(m), m)) as Tensor
  const general = add(g, mul(eye(m), 9)) as Tensor
  const b = normal(key(9), [m]) as Tensor
  const band = (lower: number): S.CsrMatrix =>
    S.csrAdd(
      S.csrAdd(
        S.diagCsr(Array.from({ length: m }, () => 4)),
        S.diagCsr(
          Array.from({ length: m - 1 }, () => -1),
          1,
          m,
        ),
      ),
      S.diagCsr(
        Array.from({ length: m - 1 }, () => lower),
        -1,
        m,
      ),
    )
  const symmetric = band(-1)
  const convection = band(-1.2)

  /** The same operator with its tensor products only: the solvers take the round trip through tensors. */
  const bare = (a: S.CsrMatrix | Tensor): S.LinearOperator => {
    const op = S.asOperator(a)
    return { shape: op.shape, matvec: op.matvec, ...(op.rmatvec === undefined ? {} : { rmatvec: op.rmatvec }) }
  }
  const solvers = { cg: S.cg, minres: S.minres, gmres: S.gmres, bicgstab: S.bicgstab } as const

  it.each([
    ['cg', 'a dense SPD matrix', spd],
    ['minres', 'a dense SPD matrix', spd],
    ['gmres', 'a dense general matrix', general],
    ['bicgstab', 'a dense general matrix', general],
    ['cg', 'a symmetric CSR matrix', symmetric],
    ['minres', 'a symmetric CSR matrix', symmetric],
    ['gmres', 'a CSR matrix', convection],
    ['bicgstab', 'a CSR matrix', convection],
  ] as const)('%s on %s: the iterate, the history and the count', (name, _what, a) => {
    const options = { rtol: 1e-10, maxIterations: 200 }
    const fast = solvers[name](a, b, options)
    const slow = solvers[name](bare(a), b, options)
    expect(fast.converged).toBe(true)
    expect(fast.iterations).toBe(slow.iterations)
    expectSameBits(toFlat(fast.x), toFlat(slow.x))
    expectSameBits(fast.history, slow.history)
  })

  it('eigsh and svds on an operator with kernels have the bits of the run without them', () => {
    const fast = S.eigsh(spd, 2, { which: 'LA' })
    const slow = S.eigsh(bare(spd), 2, { which: 'LA' })
    expectSameBits(toFlat(fast.values), toFlat(slow.values))
    expectSameBits(toFlat(fast.vectors), toFlat(slow.vectors))
    const sFast = S.svds(general, 2)
    const sSlow = S.svds(bare(general), 2)
    expectSameBits(toFlat(sFast.s), toFlat(sSlow.s))
  })
})

describe('the history of a Krylov state', () => {
  const a = S.csrAdd(S.diagCsr([4, 5, 6, 7, 8]), S.diagCsr([1, 1, 1, 1], 1, 5))
  const b = [1, 2, 3, 4, 5]

  it('is the residual norm after each step, read from the state, and a state keeps the history it had', () => {
    const algorithm = S.gmresAlgorithm(a, b, { rtol: 1e-12 })
    const s0 = algorithm.init(key(0))
    const s1 = algorithm.step(s0, { log: () => undefined, wants: () => false } as never)
    const s2 = algorithm.step(s1, { log: () => undefined, wants: () => false } as never)
    expect(s0.history).toEqual([s0.residualNorm])
    expect(s1.history).toEqual([s0.residualNorm, s1.residualNorm])
    expect(s2.history).toEqual([s0.residualNorm, s1.residualNorm, s2.residualNorm])
    // Read again: the same array, and later states did not change the earlier lists.
    expect(s1.history).toBe(s1.history)
    expect(s1.history).toHaveLength(2)
  })

  it('has one entry per iteration and one for the start, and is what the result reports', () => {
    for (const name of ['cg', 'minres', 'gmres', 'bicgstab'] as const) {
      const result = { cg: S.cg, minres: S.minres, gmres: S.gmres, bicgstab: S.bicgstab }[name](a, b, { rtol: 1e-12 })
      expect(result.history.length).toBe(result.iterations + 1)
      expect(result.history[0]).toBeGreaterThan(result.history.at(-1) ?? 0)
    }
  })
})
