import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { concordanceIndex } from './concordance.ts'
import { nelsonAalen } from './kaplan-meier.ts'
import { logRankTest } from './log-rank.ts'
import { randomSurvivalForest, survivalForestFromState } from './random-survival-forest.ts'

// A cohort whose hazard rises steeply with the first covariate and not at all with the second (fixed key).
function cohort(n: number, seed: number) {
  const x0 = toFlat(normal(key(seed), [n]))
  const x1 = toFlat(normal(key(seed + 100), [n]))
  const u = toFlat(uniform(key(seed + 200), [n]))
  const c = toFlat(uniform(key(seed + 300), [n]))
  const time = u.map((v, i) => Math.min(-Math.log(v) / Math.exp(1.5 * (x0[i] ?? 0)), 0.5 + 3 * (c[i] ?? 0)))
  const event = u.map((v, i) => (-Math.log(v) / Math.exp(1.5 * (x0[i] ?? 0)) <= 0.5 + 3 * (c[i] ?? 0) ? 1 : 0))
  return { x: x0.map((v, i) => [v, x1[i] ?? 0]), time, event }
}

// Twelve subjects with tied times and censorings, two features: small enough to enumerate every split.
const small = {
  x: [
    [0.3, 5],
    [1.1, 3],
    [0.2, 4],
    [2.2, 1],
    [1.9, 2],
    [0.7, 6],
    [1.5, 2],
    [0.1, 7],
    [2.5, 1],
    [0.9, 3],
    [1.2, 5],
    [2.0, 4],
  ],
  time: [2, 3, 3, 5, 6, 6, 7, 8, 8, 9, 11, 12],
  event: [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0],
}

/** The in-bag rows of tree b, with repeats. */
const rowsOf = (counts: readonly number[]): number[] => counts.flatMap((c, i) => Array.from({ length: c }, () => i))

describe('randomSurvivalForest splits', () => {
  it('chooses the split with the largest log-rank statistic among all thresholds of all features', () => {
    const forest = randomSurvivalForest({ trees: 1, mtry: 2, nsplit: 0, minLeaf: 1, maxDepth: 1 }).fit(small, {
      key: key(1),
    })
    const rows = rowsOf(forest.inBag[0] ?? [])
    let best = 0
    for (const f of [0, 1]) {
      const values = rows.map((i) => small.x[i]?.[f] ?? 0)
      for (const cut of new Set(values)) {
        const group = values.map((v) => (v <= cut ? 0 : 1))
        if (group.every((g) => g === 0)) continue
        const chi2 = logRankTest(
          rows.map((i) => small.time[i] ?? 0),
          rows.map((i) => small.event[i] ?? 0),
          group,
        ).statistic
        best = Math.max(best, Math.sqrt(chi2))
      }
    }
    expect(forest.trees[0]?.statistic[0]).toBeCloseTo(best, 10)
  })

  it('chooses the split with the largest log-rank score statistic, by the definition written out', () => {
    const forest = randomSurvivalForest({
      trees: 1,
      mtry: 2,
      nsplit: 0,
      minLeaf: 1,
      maxDepth: 1,
      splitRule: 'logrank-score',
    }).fit(small, {
      key: key(2),
    })
    const rows = rowsOf(forest.inBag[0] ?? []).sort((a, b) => (small.time[a] ?? 0) - (small.time[b] ?? 0))
    const m = rows.length
    // Log-rank scores: the event indicator minus the Nelson-Aalen estimate at the subject's time (ties share it).
    const score: number[] = []
    let hazard = 0
    for (let k = 0; k < m; ) {
      let end = k
      let d = 0
      while (end < m && small.time[rows[end] ?? 0] === small.time[rows[k] ?? 0]) d += small.event[rows[end++] ?? 0] ?? 0
      hazard += d / (m - k)
      for (let j = k; j < end; j++) score.push((small.event[rows[j] ?? 0] ?? 0) - hazard)
      k = end
    }
    const mean = score.reduce((a, b) => a + b, 0) / m
    const spread = score.reduce((a, b) => a + (b - mean) ** 2, 0)
    let best = 0
    for (const f of [0, 1]) {
      const values = rows.map((i) => small.x[i]?.[f] ?? 0)
      for (const cut of new Set(values)) {
        const nLeft = values.filter((v) => v <= cut).length
        if (nLeft === 0 || nLeft === m) continue
        const sum = score.reduce((a, s, k) => a + ((values[k] ?? 0) <= cut ? s : 0), 0)
        const variance = (nLeft * (m - nLeft) * spread) / (m * (m - 1))
        best = Math.max(best, Math.abs(sum - nLeft * mean) / Math.sqrt(variance))
      }
    }
    expect(forest.trees[0]?.statistic[0]).toBeCloseTo(best, 10)
  })

  it('keeps every leaf at least minLeaf subjects and stops at maxDepth', () => {
    const d = cohort(80, 3)
    const forest = randomSurvivalForest({ trees: 4, minLeaf: 6, maxDepth: 3 }).fit(d, { key: key(3) })
    for (const tree of forest.trees) {
      const leaves = tree.feature.map((f, i) => (f < 0 ? (tree.size[i] ?? 0) : Number.POSITIVE_INFINITY))
      expect(Math.min(...leaves)).toBeGreaterThanOrEqual(6)
      expect(tree.feature.length).toBeLessThanOrEqual(15)
    }
  })
})

describe('randomSurvivalForest predictions', () => {
  it('is the Nelson-Aalen estimate of the bootstrap sample with no split, and survival is exp(-H)', () => {
    const forest = randomSurvivalForest({ trees: 1, maxDepth: 0 }).fit(small, { key: key(4) })
    const rows = rowsOf(forest.inBag[0] ?? [])
    const na = nelsonAalen(
      rows.map((i) => small.time[i] ?? 0),
      rows.map((i) => small.event[i] ?? 0),
    )
    const times = [0, 2, 3.5, 6, 9, 20]
    const h = toFlat(forest.cumulativeHazard([[0, 0]], times))
    const s = toFlat(forest.survival([[0, 0]], times))
    for (const [j, t] of times.entries()) {
      let expected = 0
      for (const [k, tk] of na.time.entries()) if (tk <= t) expected = na.cumulativeHazard[k] ?? expected
      expect(h[j]).toBeCloseTo(expected, 12)
      expect(s[j]).toBeCloseTo(Math.exp(-expected), 12)
    }
  })

  it('has a mortality that is the cumulative hazard summed over the training event times', () => {
    const d = cohort(60, 5)
    const forest = randomSurvivalForest({ trees: 6, minLeaf: 4 }).fit(d, { key: key(5) })
    const rows = [d.x[0] ?? [], d.x[1] ?? [], d.x[2] ?? []]
    const mortality = toFlat(forest.mortality(rows))
    const h = toFlat(forest.cumulativeHazard(rows, forest.eventTimes))
    const m = forest.eventTimes.length
    for (const i of [0, 1, 2])
      expect(mortality[i]).toBeCloseTo(
        h.slice(i * m, (i + 1) * m).reduce((a, b) => a + b, 0),
        9,
      )
  })

  it('has survival curves that fall from one, and ranks a high-hazard subject as riskier', () => {
    const d = cohort(150, 6)
    const forest = randomSurvivalForest({ trees: 25, minLeaf: 5 }).fit(d, { key: key(6) })
    const grid = [0, 0.25, 0.5, 1, 2, 4]
    const s = toFlat(
      forest.survival(
        [
          [-1.5, 0],
          [0, 0],
          [1.5, 0],
        ],
        grid,
      ),
    )
    for (let i = 0; i < 3; i++) {
      expect(s[i * 6]).toBe(1)
      for (let j = 1; j < 6; j++) expect(s[i * 6 + j]).toBeLessThanOrEqual((s[i * 6 + j - 1] ?? 0) + 1e-12)
    }
    expect(s[5 + 6 * 2]).toBeLessThan(s[5] ?? 0)
    const mortality = toFlat(
      forest.mortality([
        [-1.5, 0],
        [1.5, 0],
      ]),
    )
    expect(mortality[1]).toBeGreaterThan(mortality[0] ?? 0)
  })
})

describe('randomSurvivalForest out-of-bag scores', () => {
  const d = cohort(150, 7)
  const forest = randomSurvivalForest({ trees: 25, minLeaf: 5 }).fit(d, { key: key(7) })

  it('uses only the trees that did not draw the subject, and has a good out-of-bag concordance', () => {
    const oob = toFlat(forest.oobMortality())
    expect(oob.length).toBe(150)
    const inEvery = forest.inBag.every((counts) => (counts[0] ?? 0) > 0)
    expect(Number.isNaN(oob[0] ?? 0)).toBe(inEvery)
    const c = forest.oobConcordance()
    expect(c).toBeGreaterThan(0.65)
    const direct = concordanceIndex(
      d.time,
      d.event,
      oob.map((v) => (Number.isFinite(v) ? v : 0)),
    ).concordance
    expect(Math.abs(c - direct)).toBeLessThan(0.05)
  })

  it('ranks the informative feature above a noise feature by permutation importance', () => {
    const importance = toFlat(forest.permutationImportance({ key: key(8) }))
    expect(importance.length).toBe(2)
    expect(importance[0]).toBeGreaterThan(0.05)
    expect(importance[0]).toBeGreaterThan((importance[1] ?? 0) + 0.05)
  })

  it('is a function of the key', () => {
    const again = randomSurvivalForest({ trees: 25, minLeaf: 5 }).fit(d, { key: key(7) })
    expect(toFlat(again.mortality(d.x))).toEqual(toFlat(forest.mortality(d.x)))
    const other = randomSurvivalForest({ trees: 25, minLeaf: 5 }).fit(d, { key: key(70) })
    expect(toFlat(other.mortality(d.x))).not.toEqual(toFlat(forest.mortality(d.x)))
  })
})

describe('randomSurvivalForest validation', () => {
  it('refuses bad hyperparameters, data without events and rows of the wrong width', () => {
    expect(() => randomSurvivalForest({ trees: 0 })).toThrow(/trees/)
    expect(() => randomSurvivalForest({ minLeaf: 0 })).toThrow(/minLeaf/)
    expect(() => randomSurvivalForest().fit({ x: [[1], [2]], time: [1, 2], event: [0, 0] })).toThrow(
      /at least one event/,
    )
    const forest = randomSurvivalForest({ trees: 2 }).fit(small, { key: key(1) })
    expect(() => forest.mortality([[1, 2, 3]])).toThrow(/2 features/)
  })
})

describe('a forest from its plain data', () => {
  it('gives the curves of the forest it was taken from', () => {
    const data = { x: toFlat(uniform(key(1), [40])).map((v) => [v]), time: toFlat(uniform(key(2), [40])) }
    const grown = randomSurvivalForest({ trees: 8 }).fit(data, { key: key(3) })
    const sent = JSON.parse(JSON.stringify({ trees: grown.trees, inBag: grown.inBag }))
    const revived = survivalForestFromState(data, sent)
    expect(toFlat(revived.survival([[0.3]]))).toEqual(toFlat(grown.survival([[0.3]])))
    expect(revived.oobConcordance()).toBe(grown.oobConcordance())
    expect(() => survivalForestFromState(data, { trees: [], inBag: [] })).toThrow(/trees/)
  })
})
