import { learnGolden, num } from '../../testing/learn.ts'
import { key } from '../random/index.ts'
import { type Tensor, toArray } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { canonicalLabels } from './_support.ts'
import { fuzzyCMeans, fuzzyCMeansAlgorithm } from './fuzzy.ts'

const rowsOf = (t: Tensor): number[][] => toArray(t) as number[][]
const argmaxRows = (u: readonly (readonly number[])[]): number[] =>
  u.map((row) => row.reduce((best, v, j) => (v > (row[best] ?? Number.NEGATIVE_INFINITY) ? j : best), 0))

// The clusters ordered by the first row whose strongest membership is in them: centres, membership columns and labels.
const inFirstSeenOrder = (
  centres: readonly (readonly number[])[],
  memberships: readonly (readonly number[])[],
): { readonly centres: number[][]; readonly memberships: number[][]; readonly labels: number[] } => {
  const hard = argmaxRows(memberships)
  const order = [...new Set(hard)]
  return {
    centres: order.map((c) => [...(centres[c] ?? [])]),
    memberships: memberships.map((row) => order.map((c) => row[c] ?? 0)),
    labels: canonicalLabels(hard),
  }
}

// Fuzzy c-means from given centres against Bezdek's alternation written out in numpy (scikit-learn has no fuzzy
// c-means), then the estimator, which starts from its own draw, on the same overlapping blobs.
learnGolden('fuzzy c-means against the alternation of Bezdek', 'cluster/fuzzy', {
  fuzzy: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const s = runAlgorithm(fuzzyCMeansAlgorithm(x, rowsOf(init), num(p, 'm'), 1e-12), { maxSteps: 20000 }).state
    const c = init.shape[0] ?? 1
    const u = Array.from({ length: s.memberships.length / c }, (_, i) => s.memberships.slice(i * c, (i + 1) * c))
    return { ...inFirstSeenOrder(s.centres, u), objective: [s.objective] }
  },
})

learnGolden('the fuzzyCMeans estimator against the alternation of Bezdek', 'cluster/fuzzy', {
  fuzzy: (inputs, p) => {
    const [x, init] = inputs as [Tensor, Tensor]
    const fit = fuzzyCMeans({ nClusters: init.shape[0] ?? 1, m: num(p, 'm'), tol: 1e-12, maxIterations: 20000 }).fit(
      { x },
      { key: key(0) },
    )
    const u = fit.params.memberships
    const d2 = (row: readonly number[], c: readonly number[]): number =>
      row.reduce((a, v, q) => a + (v - (c[q] ?? 0)) ** 2, 0)
    const rows = rowsOf(x)
    const objective = rows.reduce(
      (a, row, i) => a + fit.params.centres.reduce((b, c, k) => b + (u[i]?.[k] ?? 0) ** num(p, 'm') * d2(row, c), 0),
      0,
    )
    return { ...inFirstSeenOrder(fit.params.centres, u), objective: [objective] }
  },
})
