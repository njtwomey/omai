/** The dense linear algebra workloads: solves, factorisations, eigenvalues, the SVD, triangular solves, the inverse, Sylvester and a differentiated Gaussian density. */
import type { Value } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'linalg'

export const linalgWorkloads: readonly Workload[] = [
  {
    id: 'linalg/solve-400',
    group: g,
    title: 'solve with one 50 x 50 matrix and a batch of 400 right-hand sides, x 5',
    setup: async (use) => {
      const { solve } = await use('numerics/linalg')
      const { eye, add, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = add(normal(key(1), [50, 50], { scale: 0.2 }), mul(eye(50), 4))
      const b = normal(key(2), [400, 50, 1])
      return () => repeat(5, () => solve(a, b))
    },
  },
  {
    id: 'linalg/vmap-solve-400',
    group: g,
    title: 'vmap of solve over 400 vectors with one 50 x 50 matrix, x 5',
    setup: async (use) => {
      const { solve } = await use('numerics/linalg')
      const { vmap } = await use('autodiff')
      const { eye, add, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = add(normal(key(1), [50, 50], { scale: 0.2 }), mul(eye(50), 4))
      const bs = normal(key(2), [400, 50])
      const f = vmap((b: Value): Value => solve(a, b))
      return () => repeat(5, () => f(bs))
    },
  },
  {
    id: 'linalg/choSolve',
    group: g,
    title: 'choSolve with a 100 x 100 factor and 50 right-hand sides, x 20',
    setup: async (use) => {
      const { cholesky, choSolve } = await use('numerics/linalg')
      const { eye, add, mul, matmul, swapaxes } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100, 100])
      const l = cholesky(add(matmul(x, swapaxes(x, 0, 1)), mul(eye(100), 100)))
      const b = normal(key(2), [100, 50])
      return () => repeat(20, () => choSolve(l, b))
    },
  },
  {
    id: 'linalg/cholesky-100',
    group: g,
    title: 'cholesky of a 100 x 100 matrix, x 50',
    setup: async (use) => {
      const { cholesky } = await use('numerics/linalg')
      const { eye, add, mul, matmul, swapaxes } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [100, 100])
      const a = add(matmul(x, swapaxes(x, 0, 1)), mul(eye(100), 100))
      return () => repeat(50, () => cholesky(a))
    },
  },
  {
    id: 'linalg/eigh-300',
    group: g,
    title: 'eigh of a 300 x 300 symmetric matrix',
    setup: async (use) => {
      const { eigh } = await use('numerics/linalg')
      const { add, mul, swapaxes } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [300, 300])
      const a = mul(add(x, swapaxes(x, 0, 1)), 0.5)
      return () => {
        const r = eigh(a)
        return { values: r.eigenvalues, vectors: r.eigenvectors }
      }
    },
  },
  {
    id: 'linalg/eigvalsh-200',
    group: g,
    title: 'eigvalsh of a 200 x 200 symmetric matrix, x 3',
    setup: async (use) => {
      const { eigvalsh } = await use('numerics/linalg')
      const { add, mul, swapaxes } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [200, 200])
      const a = mul(add(x, swapaxes(x, 0, 1)), 0.5)
      return () => repeat(3, () => eigvalsh(a))
    },
  },
  {
    id: 'linalg/svd-500x50',
    group: g,
    title: 'svd of a 500 x 50 matrix, x 2',
    setup: async (use) => {
      const { svd } = await use('numerics/linalg')
      const { key, normal } = await use('random')
      const a = normal(key(1), [500, 50])
      return () =>
        repeat(2, () => {
          const r = svd(a)
          return { s: r.s, u: r.u, vh: r.vh }
        })
    },
    changes: 'the tall SVD reduces by QR first (last bits)',
  },
  {
    id: 'linalg/qr-300x210',
    group: g,
    title: 'qr of a 300 x 210 matrix',
    setup: async (use) => {
      const { qr } = await use('numerics/linalg')
      const { key, normal } = await use('random')
      const a = normal(key(1), [300, 210])
      return () => {
        const r = qr(a)
        return { q: r.q, r: r.r }
      }
    },
  },
  {
    id: 'linalg/triangular-solve-200',
    group: g,
    title: 'solveTriangular with a 200 x 200 matrix and 200 right-hand sides, x 5',
    setup: async (use) => {
      const { solveTriangular } = await use('numerics/linalg')
      const { eye, add, mul, tril } = await use('tensor')
      const { key, normal } = await use('random')
      const l = add(tril(normal(key(1), [200, 200], { scale: 0.1 })), mul(eye(200), 3))
      const b = normal(key(2), [200, 200])
      return () => repeat(5, () => solveTriangular(l, b, { lower: true }))
    },
  },
  {
    id: 'linalg/inv-150',
    group: g,
    title: 'inv of a 150 x 150 matrix, x 3',
    setup: async (use) => {
      const { inv } = await use('numerics/linalg')
      const { eye, add, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = add(normal(key(1), [150, 150], { scale: 0.2 }), mul(eye(150), 4))
      return () => repeat(3, () => inv(a))
    },
    changes: 'the forward inverse is formed from the LU factors, as LAPACK getri (last bits)',
  },
  {
    id: 'linalg/sylvester-30',
    group: g,
    title: 'solveSylvester for 30 x 30 matrices',
    setup: async (use) => {
      const { solveSylvester } = await use('numerics/linalg')
      const { eye, add, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = add(normal(key(1), [30, 30], { scale: 0.2 }), mul(eye(30), 3))
      const b = add(normal(key(2), [30, 30], { scale: 0.2 }), mul(eye(30), -3))
      const q = normal(key(3), [30, 30])
      return () => solveSylvester(a, b, q)
    },
    changes: 'Bartels-Stewart instead of the Kronecker system (last bits)',
  },
  {
    id: 'linalg/sylvester-5',
    group: g,
    title: 'solveSylvester for 5 x 5 matrices, x 100 (the size where the new route was reported slower)',
    setup: async (use) => {
      const { solveSylvester } = await use('numerics/linalg')
      const { eye, add, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const a = add(normal(key(1), [5, 5], { scale: 0.2 }), mul(eye(5), 3))
      const b = add(normal(key(2), [5, 5], { scale: 0.2 }), mul(eye(5), -3))
      const q = normal(key(3), [5, 5])
      return () => repeat(100, () => solveSylvester(a, b, q))
    },
    changes: 'Bartels-Stewart instead of the Kronecker system (last bits)',
  },
  {
    id: 'linalg/mvn-covariance-grad',
    group: g,
    title: 'gradient of the log-density of a 30-dimensional normal in its covariance, 200 points, x 5',
    setup: async (use) => {
      const { grad } = await use('autodiff')
      const { multivariateNormal } = await use('dists')
      const { eye, add, mul, matmul, swapaxes, sum, zeros } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [30, 30], { scale: 0.2 })
      const sigma = add(matmul(a, swapaxes(a, 0, 1)), eye(30))
      const xs = normal(key(2), [200, 30])
      const mu = zeros([30])
      const loglik = (s: Value): Value => sum(multivariateNormal(mu, { covariance: s }).logProb(xs))
      const dloglik = grad(loglik)
      return () => repeat(5, () => dloglik(mul(sigma, 1)))
    },
    changes: 'derivatives through a shared factor take the fast route (last bits)',
  },
]
