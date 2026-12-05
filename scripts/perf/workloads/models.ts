/**
 * The model workloads of the second round: a generalised additive model with two smooths and with a tensor smooth, support vector
 * classification and regression, Ward and spectral clustering, a Gaussian process predicting after one fit, the relevance vector
 * machine, non-negative least squares and a logistic regression by iteratively reweighted least squares. The datasets are drawn from
 * keys in the workload (not from the dataset generators), so both trees fit the same numbers.
 */
import type { Tensor } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Use, Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'models'

/** n points in the unit square and a response that is smooth in each coordinate and in their product, with noise. */
async function surface(use: Use, n: number, seed: number): Promise<{ x: Tensor; y: Tensor }> {
  const { add, cos, mul, sin, stack } = await use('tensor')
  const { key, normal, uniform } = await use('random')
  const u = uniform(key(seed), [n])
  const v = uniform(key(seed + 1), [n])
  const signal = add(add(sin(mul(u, 6)), mul(cos(mul(v, 4)), 0.5)), mul(mul(u, v), 2))
  return {
    x: stack([u, v], 1) as Tensor,
    y: add(signal, normal(key(seed + 2), [n], { scale: 0.2 })) as Tensor,
  }
}

/** A noisy one-dimensional curve: n inputs on [0, 5] (as a column) and a sine plus noise. */
async function curve(use: Use, n: number, seed: number): Promise<{ x: Tensor; y: Tensor }> {
  const { add, mul, reshape, sin } = await use('tensor')
  const { key, normal, uniform } = await use('random')
  const t = mul(uniform(key(seed), [n]), 5)
  const y = add(sin(mul(t, 1.5)), normal(key(seed + 1), [n], { scale: 0.15 }))
  return { x: reshape(t, [n, 1]) as Tensor, y: y as Tensor }
}

/** n points in the plane around the corners of a square of side 4 (four groups). */
async function plane(use: Use, n: number, seed: number): Promise<Tensor> {
  const { add, div, floor, mod, mul, stack } = await use('tensor')
  const { key, normal, uniform } = await use('random')
  const which = floor(mul(uniform(key(seed), [n]), 4))
  const cx = mul(mod(which, 2), 4)
  const cy = mul(floor(div(which, 2)), 4)
  return add(normal(key(seed + 1), [n, 2]), stack([cx, cy], 1)) as Tensor
}

/** A ring: rows of two coordinates and the label 1 outside a radius, 0 inside, with some noise on the radius. */
async function ring(use: Use, n: number, seed: number): Promise<{ x: Tensor; y: Tensor }> {
  const { add, cast, greater, square, sum } = await use('tensor')
  const { key, normal } = await use('random')
  const x = normal(key(seed), [n, 2])
  const radius = add(sum(square(x), 1), normal(key(seed + 1), [n], { scale: 0.4 }))
  return { x: x as Tensor, y: cast(greater(radius, 1.4), 'float64') as Tensor }
}

export const modelWorkloads: readonly Workload[] = [
  {
    id: 'models/gam-two-smooths',
    group: g,
    title: 'gam with two cubic regression smooths (k = 10), n = 500, REML: fit and predict',
    setup: async (use) => {
      const { gam, s } = await use('gam')
      const { x, y } = await surface(use, 500, 1)
      return () => {
        const f = gam.with({ terms: [s(0, { k: 10 }), s(1, { k: 10 })] }).fit({ x, y })
        const p = f.params
        return { pred: f.predict(x), coef: p.coef, logLambda: p.logLambda, edf: p.edf, scale: p.scale }
      }
    },
    changes: 'the tensor sums add in the pairwise order (last bits)',
  },
  {
    id: 'models/gam-tensor-smooth',
    group: g,
    title: 'gam with a tensor smooth te(x0, x1) (5 x 5 basis), n = 500, REML: fit and predict',
    setup: async (use) => {
      const { gam, te } = await use('gam')
      const { x, y } = await surface(use, 500, 1)
      return () => {
        const f = gam.with({ terms: [te([0, 1], { k: [5, 5] })] }).fit({ x, y })
        const p = f.params
        return { pred: f.predict(x), coef: p.coef, logLambda: p.logLambda, edf: p.edf, scale: p.scale }
      }
    },
    changes: 'the tensor sums add in the pairwise order (last bits)',
  },
  {
    id: 'models/svc-1000',
    group: g,
    title: 'svc with the rbf kernel (C = 1), n = 1,000 on a noisy ring: fit and predict',
    setup: async (use) => {
      const { svc } = await use('svm')
      const { x, y } = await ring(use, 1000, 1)
      return () => {
        const f = svc.with({ kernel: 'rbf', C: 1, gamma: 1 }).fit({ x, y })
        return { pred: f.predict(x), nSupport: f.params.nSupport }
      }
    },
  },
  {
    id: 'models/svr-500',
    group: g,
    title: 'svr with the rbf kernel (C = 10, epsilon 0.05), n = 500 on a noisy curve: fit and predict',
    setup: async (use) => {
      const { svr } = await use('svm')
      const { x, y } = await curve(use, 500, 1)
      return () => {
        const f = svr.with({ kernel: 'rbf', C: 10, epsilon: 0.05, gamma: 1 }).fit({ x, y })
        return { pred: f.predict(x), intercept: f.params.intercept }
      }
    },
  },
  {
    id: 'models/agglomerative-ward-1000',
    group: g,
    title: 'agglomerativeClustering with ward linkage into 4 clusters, n = 1,000 points in the plane',
    setup: async (use) => {
      const { agglomerativeClustering } = await use('cluster')
      const x = await plane(use, 1000, 1)
      return () => {
        const f = agglomerativeClustering.with({ nClusters: 4, linkage: 'ward' }).fit({ x })
        return { labels: f.params.labels, merges: f.params.merges }
      }
    },
  },
  {
    id: 'models/spectral-300',
    group: g,
    title:
      'spectralClustering into 4 clusters (rbf affinity, gamma 0.5), n = 300 points in the plane, each call on shifted points',
    setup: async (use) => {
      const { spectralClustering } = await use('cluster')
      const { key } = await use('random')
      const { add } = await use('tensor')
      const x = await plane(use, 300, 1)
      let call = 0
      return () => {
        // The newer tree keeps the last embeddings, found by the values of the rows: the same points fitted again would be answered
        // from that memo. Every call after the first moves the points by a few units in the last place.
        const points = add(x, call++ * 1e-9)
        return spectralClustering
          .with({ nClusters: 4, affinity: 'rbf', gamma: 0.5 })
          .fit({ x: points }, { key: key(0) }).params.labels
      }
    },
  },
  {
    id: 'models/gp-predict-300',
    group: g,
    title:
      'gpRegression fitted once on n = 300 (rbf kernel, no hyperparameter search): predictWithStd at 100 points, x 5',
    setup: async (use) => {
      const { gpRegression } = await use('gp')
      const { rbfKernel } = await use('kernels')
      const { mul, reshape } = await use('tensor')
      const { key, uniform } = await use('random')
      const { x, y } = await curve(use, 300, 1)
      const query = reshape(mul(uniform(key(9), [100]), 5), [100, 1])
      const fitted = gpRegression
        .with({ kernel: rbfKernel({ lengthScale: 0.7 }), alpha: 0.05, optimise: false })
        .fit({ x, y })
      return () => repeat(5, () => fitted.predictWithStd(query))
    },
  },
  {
    id: 'models/rvm-200',
    group: g,
    title: 'relevanceVectorMachine with the default kernel, n = 200 on a noisy curve, 40 updates: fit and predict',
    setup: async (use) => {
      const { relevanceVectorMachine } = await use('gp')
      const { x, y } = await curve(use, 200, 1)
      return () => {
        const f = relevanceVectorMachine.with({ maxIter: 40 }).fit({ x, y })
        return { pred: f.predict(x), relevant: f.params.relevant }
      }
    },
    changes: 'the posterior covariance from the Cholesky inverse of the precision (last bits)',
  },
  {
    id: 'models/nnls-500x50',
    group: g,
    title: 'nnls on a 500 x 50 matrix with a sparse non-negative solution',
    setup: async (use) => {
      const { nnls } = await use('optim')
      const { add, matmul, mul, relu, sub } = await use('tensor')
      const { key, normal } = await use('random')
      const a = normal(key(1), [500, 50])
      const w = mul(relu(sub(normal(key(2), [50]), 0.3)), 2)
      const b = add(matmul(a, w), normal(key(3), [500], { scale: 0.1 }))
      return () => {
        const r = nnls(a, b)
        return { x: r.x, residualNorm: r.residualNorm }
      }
    },
    changes: 'each active-set step solves by a Cholesky factor, not an SVD (agreement 1.8e-13)',
  },
  {
    id: 'models/logistic-irls-5000x20',
    group: g,
    title: 'linearModel binomial by iteratively reweighted least squares, 5,000 x 20: fit and predict',
    setup: async (use) => {
      const { linearModel } = await use('linear')
      const { add, cast, greater, matmul, mul } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [5000, 20])
      const w = mul(normal(key(2), [20]), 0.5)
      const score = add(matmul(x, w), normal(key(3), [5000], { scale: 1 }))
      const y = cast(greater(score, 0), 'float64')
      return () => {
        const f = linearModel({ family: 'binomial', solver: 'irls', alpha: 0 }).fit({ x, y })
        return {
          coef: f.params.coef,
          intercept: f.params.intercept,
          iterations: f.params.iterations,
          pred: f.predict(x),
        }
      }
    },
  },
]
