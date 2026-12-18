import { describe, expect, it } from 'vitest'
import { studentT } from '../dists/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, asTensor, concat, item, sum, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { dirichletProcessMixture, dpMixtureAlgorithm, dpMixtureLogJoint, dpMixturePrior } from './bayesian.ts'

/** Every way to put `n` rows into clusters, as labels that first appear in order. */
const partitions = (n: number): number[][] =>
  n === 0
    ? [[]]
    : partitions(n - 1).flatMap((p) => {
        const used = p.reduce((a, b) => Math.max(a, b), -1) + 1
        return Array.from({ length: used + 1 }, (_, k) => [...p, k])
      })

describe('dpMixtureLogJoint', () => {
  it('is the Chinese restaurant process times the Student t predictive of one row after another', () => {
    const x = [1.2, -0.7, 0.3, 4.1, 3.5]
    const labels = [0, 0, 1, 1, 0]
    const alpha = 0.7
    const prior = dpMixturePrior(
      x.map((v) => [v]),
      { spread: 0.3, kappa: 0.2 },
    )
    const m0 = toFlat(prior.mean)[0] ?? 0
    const s0 = toFlat(prior.scale)[0] ?? 0
    let total = 0
    for (let i = 0; i < x.length; i++) {
      const members = x.slice(0, i).filter((_, j) => labels[j] === labels[i])
      const n = members.length
      const y = members.map((v) => v - m0)
      const kappa = prior.kappa + n
      const centre = y.reduce((a, b) => a + b, 0) / kappa
      const psi = s0 + y.reduce((a, b) => a + b * b, 0) - kappa * centre * centre
      const df = prior.dof + n
      const scale = Math.sqrt((psi * (kappa + 1)) / (kappa * df))
      total += Math.log((n === 0 ? alpha : n) / (i + alpha))
      total += item(studentT(df, m0 + centre, scale).logProb(x[i] as number) as Tensor)
    }
    expect(
      dpMixtureLogJoint(
        x.map((v) => [v]),
        labels,
        prior,
        alpha,
      ),
    ).toBeCloseTo(total, 10)
  })
})

describe('dpMixtureAlgorithm', () => {
  it('visits partitions in proportion to their posterior probability', () => {
    const x = [[0], [0.4], [1.5], [2.2], [3]]
    const prior = dpMixturePrior(x, { spread: 0.3 })
    const all = partitions(5)
    expect(all).toHaveLength(52)
    const weights = all.map((p) => Math.exp(dpMixtureLogJoint(x, p, prior, 1)))
    const whole = weights.reduce((a, b) => a + b, 0)
    const exact = Array.from(
      { length: 6 },
      (_, k) =>
        weights.filter((_, i) => Math.max(...(all[i] as number[])) + 1 === k).reduce((a, b) => a + b, 0) / whole,
    )
    const sweeps = 3000
    const run = runAlgorithm(dpMixtureAlgorithm(x, { alpha: 1, prior }), { maxSteps: sweeps, key: key(1) })
    for (let k = 1; k <= 5; k++) {
      const share = run.state.counts.slice(1).filter((v) => v === k).length / sweeps
      expect(Math.abs(share - (exact[k] ?? 0))).toBeLessThan(0.03)
    }
  })

  it('refuses rows and settings it cannot use', () => {
    expect(() => dpMixtureAlgorithm([1, 2, 3])).toThrow(/rows/)
    expect(() => dpMixtureAlgorithm([[1]], { alpha: 0 })).toThrow(/alpha/)
    expect(() => dpMixturePrior([[1]], { spread: -1 })).toThrow(/spread/)
  })
})

/** Planted round clusters of standard deviation 1, six apart. */
const planted = (k: number, each: number) => {
  const centres = [
    [0, 0],
    [6, 0],
    [0, 6],
    [6, 6],
  ]
  const x = concat(
    centres.slice(0, k).map((c, i) => add(normal(key(10 + i), [each, 2]), asTensor(c, 'float64'))),
    0,
  ) as Tensor
  return { x, truth: Array.from({ length: k * each }, (_, i) => Math.floor(i / each)) }
}

describe('dirichletProcessMixture', () => {
  const three = planted(3, 50)
  const fitted = dirichletProcessMixture
    .withObservables({ fit: 'all', predict: 'all' })
    .fit({ x: three.x }, { key: key(0) })

  it('recovers planted clusters and their number', () => {
    for (const k of [3, 4]) {
      const data = planted(k, 50)
      const model = dirichletProcessMixture.fit({ x: data.x }, { key: key(2) })
      expect(model.nClusters).toBe(k)
      expect(adjustedRandScore(data.truth, [...model.labels]).estimate.value).toBeGreaterThan(0.99)
    }
    const shares = fitted.clusterShares
    expect(shares.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    expect((shares[3] ?? 0) + (shares[4] ?? 0)).toBeGreaterThan(0.9)
  })

  it('weighs new rows against the clusters and against a cluster not yet seen', () => {
    const near = [
      [0, 0],
      [6, 0],
      [0, 6],
    ]
    const predicted = toFlat(fitted.predict(near))
    expect(new Set(predicted).size).toBe(3)
    const proba = fitted.predictProba([...near, [40, 40]])
    expect(proba.shape).toEqual([4, 4])
    for (const row of toArray(proba) as number[][]) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    expect((toArray(proba) as number[][])[3]?.[3]).toBeGreaterThan(0.99)
    const density = toFlat(fitted.scoreSamples([...near, [40, 40]]))
    expect(density[3]).toBeLessThan((density[0] ?? 0) - 10)
    expect(fitted.means.shape).toEqual([3, 2])
    expect(fitted.covariances.shape).toEqual([3, 2, 2])
    expect(item(sum(fitted.weights) as Tensor)).toBeCloseTo(1, 12)
  })

  it('records each sweep and the log joint of each query, and comes back from its parameters', () => {
    const logJoint = Array.from(toFlat(fitted.observed['dp/logJoint'].values))
    expect(logJoint).toHaveLength(100)
    expect(toFlat(fitted.observed['dp/clusters'].values)).toHaveLength(100)
    const query = fitted.query(three.x)
    expect(query.observed['query/logJoint'].shape).toEqual([150, 4])
    const again = dirichletProcessMixture.revive(fitted.params)
    expect(toArray(again.predictProba(three.x))).toEqual(toArray(fitted.predictProba(three.x)))
    expect(dirichletProcessMixture.fit({ x: three.x }, { key: key(0) }).params).toEqual(fitted.params)
  })

  it('expects more clusters at a larger concentration', () => {
    const mean = (alpha: number): number => {
      const shares = dirichletProcessMixture
        .with({ alpha, sweeps: 40 })
        .fit({ x: three.x }, { key: key(3) }).clusterShares
      return shares.reduce((a, share, k) => a + share * k, 0)
    }
    expect(mean(20)).toBeGreaterThan(mean(0.1) + 3)
  })
})
