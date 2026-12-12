import { describe, expect, it } from 'vitest'
import { arange, cast, div, greater, mod, mul, sliceAxis, stack, toArray, toFlat } from '../tensor/index.ts'
import { decisionTreeClassifier, type FittedTree, predictTree } from '../trees/index.ts'
import { ensembleRuleList, ensembleRuleLists, harvestConditions } from './ensemble.ts'
import { argmaxOf, predictCounts } from './rule.ts'

const index = arange(40)
const x0 = div(index, 40)
const x1 = div(mod(mul(index, 7), 11), 11)
const xs = stack([x0, x1], 1)
const ys = cast(greater(x0, 0.5), 'float64')
const x = toArray(xs) as number[][]
const y = Array.from(toFlat(ys))
const flat = Float64Array.from(toFlat(xs))

/** Trees of depth 3 on three halves of the rows: each sees the same rule through different splits. */
const forest = (): FittedTree[] =>
  [0, 1, 2].map((part) => {
    const rows = Array.from(toFlat(sliceAxis(index, 0, 0, 40))).filter((i) => i % 3 !== part)
    return decisionTreeClassifier({ maxDepth: 3, record: 0 }).fit(
      { x: rows.map((i) => x[i] ?? []), y: rows.map((i) => y[i] ?? 0) },
      { explain: false },
    ).params
  })

/** A depth-2 tree written out: the root splits x0 at 0.5 and its right child splits x1 at 100, which no row crosses. */
const redundant: FittedTree = {
  task: 'classification',
  classes: [0, 1],
  nFeatures: 2,
  feature: [0, -2, 1, -2, -2],
  threshold: [0.5, -2, 100, -2, -2],
  left: [1, -1, 3, -1, -1],
  right: [2, -1, 4, -1, -1],
  value: [
    [20, 20],
    [20, 0],
    [0, 20],
    [0, 20],
    [0, 0],
  ],
  impurity: [0.5, 0, 0, 0, 0],
  nSamples: [40, 20, 20, 20, 0],
  weightedNSamples: [40, 20, 20, 20, 0],
  missingLeft: [false, false, false, false, false],
  categories: [[], [], [], [], []],
}

describe('harvestConditions', () => {
  it('takes the condition of every non-root node down to the depth, from the node regions', () => {
    const conditions = harvestConditions([redundant], 2)
    expect(conditions.map((c) => c.map((l) => `${l.feature}${l.op}${l.value}`))).toEqual([
      ['0<=0.5'],
      ['0>0.5'],
      ['0>0.5', '1<=100'],
      ['0>0.5', '1>100'],
    ])
    expect(harvestConditions([redundant], 1)).toHaveLength(2)
    expect(harvestConditions([redundant, redundant], 2)).toHaveLength(8)
  })

  it('refuses a tree with a categorical split', () => {
    const categorical: FittedTree = { ...redundant, categories: [[1], [], [], [], []] }
    expect(() => harvestConditions([categorical], 2)).toThrow(/categorical/)
  })
})

describe('ensembleRuleList', () => {
  it('prunes the literal no row crosses and merges the conditions that become equal', () => {
    const list = ensembleRuleList([redundant], { x, y })
    // The two conditions below the right child collapse onto x0 > 0.5 (the second one covers no row and is dropped).
    expect(list.pool.map((c) => c.literals.map((l) => `${l.feature}${l.op}${l.value}`))).toEqual([
      ['0<=0.5'],
      ['0>0.5'],
    ])
    expect(list.pool.map((c) => [c.covered, c.frequency, c.label, c.error])).toEqual([
      [21, 21 / 40, 0, 0],
      [19, 19 / 40, 1, 0],
    ])
  })

  it('finds the rule the trees share and classifies the training rows with a short list', () => {
    const list = ensembleRuleList(forest(), { x, y })
    expect(list.rules.length).toBeLessThanOrEqual(3)
    const counts = predictCounts(list.model, flat)
    let errors = 0
    for (let i = 0; i < 40; i++) {
      const predicted = list.model.classes[argmaxOf(counts.slice(i * 2, i * 2 + 2))]
      if (predicted !== y[i]) errors++
    }
    expect(errors).toBe(0)
    // What the rules capture and what the default takes add up to every row.
    expect(list.rules.reduce((s, r) => s + r.captured, 0)).toBeLessThanOrEqual(1)
    expect(list.model.kind).toBe('list')
  })

  it('takes the larger cover first and stops when the default is as good', () => {
    const list = ensembleRuleList([redundant], { x, y })
    // Both conditions are exact; the one covering 21 rows goes first, and the 19 left are all class 1: the default.
    expect(list.rules.map((r) => [r.label, r.captured, r.error])).toEqual([[0, 21 / 40, 0]])
    expect(list.defaultLabel).toBe(1)
    expect(list.model.defaultCounts).toEqual([0, 19])
    expect(list.model.rules[0]?.counts).toEqual([21, 0])
  })

  it('matches the labels of an explicit target and follows a flipped one', () => {
    const flipped = y.map((v) => 1 - v)
    const list = ensembleRuleList([redundant], { x, y }, { target: flipped })
    expect(list.rules.map((r) => r.label)).toEqual([1])
    expect(list.defaultLabel).toBe(0)
  })

  it('imitates the ensemble with target ensemble: the vote of the trees stands for the labels', () => {
    const trees = forest()
    const own = ensembleRuleList(trees, { x }, { target: 'ensemble' })
    const votes = new Array<number>(40).fill(0)
    const predictions = trees.map((tree) => toFlat(predictTree(tree, x)))
    for (let i = 0; i < 40; i++) votes[i] = predictions.filter((p) => p[i] === 1).length * 2 > trees.length ? 1 : 0
    const explicit = ensembleRuleList(trees, { x }, { target: votes })
    expect(own.model).toEqual(explicit.model)
    expect(own.rules).toEqual(explicit.rules)
  })

  it('drops rare conditions with minFrequency, and the list is capped by maxRules and shortened by minCoverage', () => {
    // A stump at x0 = 0.05 has a condition on 3 of the 40 rows and one on the other 37.
    const rareStump: FittedTree = {
      ...redundant,
      threshold: [0.05, -2, -2],
      feature: [0, -2, -2],
      left: [1, -1, -1],
      right: [2, -1, -1],
      value: [
        [20, 20],
        [3, 0],
        [17, 20],
      ],
      nSamples: [40, 3, 37],
      weightedNSamples: [40, 3, 37],
      impurity: [0.5, 0, 0.5],
      missingLeft: [false, false, false],
      categories: [[], [], []],
    }
    const all = ensembleRuleList([rareStump], { x, y })
    expect(all.pool.map((c) => c.frequency)).toEqual([3 / 40, 37 / 40])
    const common = ensembleRuleList([rareStump], { x, y }, { minFrequency: 0.1 })
    expect(common.pool.map((c) => c.frequency)).toEqual([37 / 40])
    const trees = forest()
    expect(ensembleRuleList(trees, { x, y }, { maxRules: 1 }).rules.length).toBeLessThanOrEqual(1)
    // A rule must cover 30 percent of the rows left in all: the rare condition is out of the list.
    const wide = ensembleRuleList([rareStump], { x, y }, { minCoverage: 0.3 })
    expect(wide.rules.every((r) => r.captured >= 0.3)).toBe(true)
  })

  it('refuses no trees, a target of the wrong length and nothing to learn from', () => {
    expect(() => ensembleRuleList([], { x, y })).toThrow(/at least one tree/)
    expect(() => ensembleRuleList([redundant], { x, y: y.slice(0, 5) })).toThrow()
    expect(() => ensembleRuleList([redundant], { x })).toThrow()
  })
})

describe('several coverages from one harvest', () => {
  it('gives the list of a single call at each coverage', () => {
    const trees = forest()
    const coverages = [0, 0.1, 0.3, 0.6]
    const lists = ensembleRuleLists(trees, { x, y }, coverages, { decay: 0.1 })
    lists.forEach((list, i) => {
      expect(list).toEqual(ensembleRuleList(trees, { x, y }, { decay: 0.1, minCoverage: coverages[i] ?? 0 }))
      expect(list.pool).toBe(lists[0]?.pool)
    })
  })
})
