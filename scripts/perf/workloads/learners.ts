/**
 * The learner workloads: a decision tree, a random forest, gradient and histogram boosting, k-means, a group lasso over several
 * penalties, elastic-net paths and small linear programs. The datasets are drawn from keys in the workload (not from the dataset
 * generators, whose designs changed), so both trees fit the same numbers.
 */
import type { Tensor } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Use, Workload } from './types.ts'

const g = 'learners'

/** Features of `n` rows and `d` columns, a 0 or 1 label from a noisy linear score, and a real target from the same score. */
async function design(
  use: Use,
  n: number,
  d: number,
  seed: number,
): Promise<{ x: Tensor; label: number[]; target: Tensor }> {
  const { add, cast, greater, matmul, toFlat } = await use('tensor')
  const { key, normal } = await use('random')
  const x = normal(key(seed), [n, d])
  const w = normal(key(seed + 1), [d])
  const score = add(matmul(x, w), normal(key(seed + 2), [n], { scale: 0.5 }))
  return { x: x as Tensor, label: toFlat(cast(greater(score, 0), 'float64')), target: score as Tensor }
}

export const learnerWorkloads: readonly Workload[] = [
  {
    id: 'learners/decision-tree',
    group: g,
    title: 'decision tree classifier, 1,000 x 10, depth 8: fit and predict',
    setup: async (use) => {
      const { decisionTreeClassifier } = await use('trees')
      const { x, label } = await design(use, 1000, 10, 1)
      return () => decisionTreeClassifier({ maxDepth: 8 }).fit({ x, y: label }).predict(x)
    },
  },
  {
    id: 'learners/random-forest',
    group: g,
    title: 'random forest classifier, 100 trees, 500 x 10: fit and predict',
    setup: async (use) => {
      const { randomForestClassifier } = await use('ensembles')
      const { key } = await use('random')
      const { x, label } = await design(use, 500, 10, 1)
      return () =>
        randomForestClassifier({ nEstimators: 100 })
          .fit({ x, y: label }, { key: key(0) })
          .predict(x)
    },
  },
  {
    id: 'learners/gradient-boosting',
    group: g,
    title: 'gradient boosting regressor, 20 stages of depth 3, 500 x 10: fit and predict',
    setup: async (use) => {
      const { gradientBoostingRegressor } = await use('ensembles')
      const { x, target } = await design(use, 500, 10, 1)
      return () => gradientBoostingRegressor({ nEstimators: 20, maxDepth: 3 }).fit({ x, y: target }).predict(x)
    },
  },
  {
    id: 'learners/hist-boosting',
    group: g,
    title: 'histogram gradient boosting classifier, 20 iterations, 1,000 x 10: fit and predict',
    setup: async (use) => {
      const { histGradientBoostingClassifier } = await use('ensembles')
      const { x, label } = await design(use, 1000, 10, 1)
      return () => histGradientBoostingClassifier({ nEstimators: 20 }).fit({ x, y: label }).predict(x)
    },
  },
  {
    id: 'learners/kmeans',
    group: g,
    title: 'k-means with 5 clusters on 2,000 x 2',
    setup: async (use) => {
      const { kMeans } = await use('cluster')
      const { key, normal } = await use('random')
      const x = normal(key(1), [2000, 2])
      return () => {
        const f = kMeans.with({ nClusters: 5 }).fit({ x }, { key: key(0) })
        return { labels: f.params.labels, inertia: f.params.inertia }
      }
    },
  },
  {
    id: 'learners/group-lasso',
    group: g,
    title: 'group lasso over 20 penalties, n = 100, d = 12, 4 groups',
    setup: async (use) => {
      const { groupLasso } = await use('linear')
      const { logspace, toFlat } = await use('tensor')
      const { x, target } = await design(use, 100, 12, 1)
      const groups = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
      const alphas = toFlat(logspace(-2, 0, 20))
      return () => alphas.map((alpha) => groupLasso({ groups, alpha }).fit({ x, y: target }).params.coef)
    },
    changes: 'solves on the Gram form (iterates differ in the last bits)',
  },
  {
    id: 'learners/enet-path',
    group: g,
    title: 'four elastic-net paths of 100 penalties, 442 x 10 (l1 ratios 1, 0.7, 0.5, 0.1)',
    setup: async (use) => {
      const { enetPath } = await use('linear')
      const { x, target } = await design(use, 442, 10, 1)
      return () =>
        [1, 0.7, 0.5, 0.1].map((l1Ratio) => {
          const p = enetPath({ x, y: target }, { l1Ratio, nAlphas: 100 })
          return { alphas: p.alphas, coefs: p.coefs, intercepts: p.intercepts }
        })
    },
    changes: 'solves on the Gram matrix (last bits)',
  },
  {
    id: 'learners/linprog-small',
    group: g,
    title: 'linprog on the 256 separability programs of 8 points in the plane (3 variables, 8 rows)',
    setup: async (use) => {
      const { linprog } = await use('optim')
      const { arange, concat, div, floor, full, mod, mul, neg, ones, pow, reshape, sub, toArray } = await use('tensor')
      const { key, normal } = await use('random')
      // the sign of each of the 8 points under each of the 256 labelings
      const bit = mod(floor(div(reshape(arange(256), [256, 1]), pow(2, reshape(arange(8), [1, 8])))), 2)
      const sign = sub(mul(bit, 2), 1)
      const plane = concat([reshape(normal(key(1), [16]), [8, 2]), ones([8, 1])], 1)
      const rows = toArray(mul(reshape(neg(sign), [256, 8, 1]), reshape(plane, [1, 8, 3]))) as number[][][]
      const ones8 = toArray(full([8], -1)) as number[]
      const free = [
        [null, null],
        [null, null],
        [null, null],
      ] as const
      const problems = rows.map((aUb) => ({ c: [0, 0, 0], aUb, bUb: ones8, bounds: free }))
      return () => problems.map((p) => linprog(p).status)
    },
    changes: 'an infeasible verdict is settled when both simplex variants agree',
  },
]
