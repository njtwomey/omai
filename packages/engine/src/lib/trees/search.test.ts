import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { exportRun, parseRun, readChannel, session } from '../trace/index.ts'
import { TREE_CLASSIFIER_FIT, TREE_PREDICT } from './channels.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from './decision-tree.ts'
import type { SplitSearchNode } from './search.ts'
import { decisionPath, type FittedTree } from './tree.ts'

const N = 60
const D = 3

/** Rows with many repeated values (so that ties and blocks of equal values occur), and three classes. */
const x = (toArray(normal(key(1), [N, D])) as number[][]).map((row) => row.map((v) => Math.round(v * 2) / 2))
const y = x.map(([a = 0, b = 0, c = 0]) => (a + b > 0.5 ? 1 : c > 0 ? 2 : 0))
const target = x.map(([a = 0, b = 0], i) => Math.round((2 * a - b + (i % 3)) * 2) / 2 + 20)
const holes = x.map((row, i) => row.map((v, j) => ((i * 7 + j * 3) % 11 === 0 ? Number.NaN : v)))
const codes = (toArray(uniform(key(2), [N, D])) as number[][]).map((row) => row.map((v) => Math.floor(v * 4)))

/** The cell of a matrix given as rows. */
const at = (rows: readonly (readonly number[])[], i: number, j: number): number => rows[i]?.[j] ?? Number.NaN

/** Every node of a search record, in preorder. */
function nodesOf(root: SplitSearchNode): SplitSearchNode[] {
  return [root, ...(root.left === null ? [] : nodesOf(root.left)), ...(root.right === null ? [] : nodesOf(root.right))]
}

/** The rank of every valid cut at a node, matrix and subsets together, with its decrease. */
function cutsOf(node: SplitSearchNode): { rank: number; decrease: number; feature: number }[] {
  const out: { rank: number; decrease: number; feature: number }[] = []
  if (node.scores !== null) {
    const scores = toFlat(node.scores)
    const ranks = node.rank === null ? scores : toFlat(node.rank)
    const d = node.scores.shape[1] as number
    for (const [i, decrease] of scores.entries())
      if (!Number.isNaN(decrease)) out.push({ rank: ranks[i] as number, decrease, feature: i % d })
  }
  if (node.subsets !== null) {
    const decrease = toFlat(node.subsets.decrease)
    const rank = node.subsets.rank === null ? decrease : toFlat(node.subsets.rank)
    const feature = toFlat(node.subsets.feature)
    for (const [i, v] of decrease.entries())
      out.push({ rank: rank[i] as number, decrease: v, feature: feature[i] as number })
  }
  return out
}

/**
 * At every node: the best cut is the one chosen, and the children's rows partition the node's. A leaf that was searched
 * had no cut worth taking, unless `waiting`: best-first growth searches a node before the leaf limit decides on it.
 */
function checkSearch(root: SplitSearchNode, minImpurityDecrease = 0, waiting = false): void {
  for (const node of nodesOf(root)) {
    const cuts = cutsOf(node)
    const best = Math.max(...cuts.map((c) => c.rank))
    const { chosen, left, right } = node
    if (chosen === null) {
      expect([left, right]).toEqual([null, null])
      if (cuts.length > 0 && !waiting)
        expect(Math.max(...cuts.map((c) => c.decrease))).toBeLessThan(minImpurityDecrease + 1e-12)
      continue
    }
    // Ties go to the cut evaluated first, so the chosen one is among the best, not necessarily the first in the matrix.
    const winners = cuts.filter((c) => c.rank === best)
    expect(winners.some((c) => c.decrease === chosen.decrease && c.feature === chosen.feature)).toBe(true)
    const [l, r, all] = [left, right, node].map((child) => (child === null ? [] : toFlat(child.rows)))
    expect([...(l ?? []), ...(r ?? [])].sort((a, b) => a - b)).toEqual([...(all ?? [])].sort((a, b) => a - b))
  }
}

/** The record has the shape of the fitted tree: the same splits, and the same number of rows at every node. */
function checkShape(root: SplitSearchNode, tree: FittedTree, id = 0): void {
  expect(root.rows.shape).toEqual([tree.nSamples[id]])
  const { chosen, left, right } = root
  if (chosen === null || left === null || right === null) {
    expect(tree.left[id]).toBe(-1)
    return
  }
  expect(tree.feature[id]).toBe(chosen.feature)
  if (chosen.categories === null) expect(tree.threshold[id]).toBe(chosen.threshold)
  else expect(tree.categories[id]).toEqual(toFlat(chosen.categories))
  checkShape(left, tree, tree.left[id])
  checkShape(right, tree, tree.right[id])
}

type ClassifierHyper = NonNullable<Parameters<typeof decisionTreeClassifier>[0]>

const watch = (hyper: ClassifierHyper) =>
  decisionTreeClassifier(hyper).withObservables({ fit: { 'tree/search': true } })

describe('the split search of a tree', () => {
  const cases: readonly (readonly [string, ClassifierHyper, number[][]])[] = [
    ['gini, depth first', {}, x],
    ['entropy, breadth first', { growth: 'breadth', criterion: 'entropy' }, x],
    ['gain ratio', { criterion: 'gain_ratio' }, x],
    ['best first with a leaf limit', { maxLeafNodes: 5 }, x],
    ['a minimum leaf size', { minSamplesLeaf: 7 }, x],
    ['one feature drawn per node', { maxFeatures: 1 }, x],
    ['random thresholds', { splitter: 'random' }, x],
    ['missing values with a direction', {}, holes],
    ['missing values with surrogates', { missing: 'surrogate' }, holes],
    ['category codes, three classes (every subset)', { categorical: [0, 1, 2] }, codes],
    ['category codes, random subsets', { categorical: [0, 2], splitter: 'random' }, codes],
    ['a minimum decrease', { minImpurityDecrease: 0.05 }, x],
    ['pruning', { ccpAlpha: 0.05 }, x],
  ]

  it.each(cases)('holds its invariants: %s', (_name, hyper, rows) => {
    const fitted = watch(hyper).fit({ x: rows, y }, { key: key(3) })
    const root = fitted.observed['tree/search']
    checkSearch(root, hyper.minImpurityDecrease, hyper.maxLeafNodes !== undefined)
    // The record is of the growth, so it has the shape of the tree before pruning.
    const grown = decisionTreeClassifier({ ...hyper, ccpAlpha: 0 }).fit({ x: rows, y }, { key: key(3) })
    checkShape(root, grown.params)
    expect(nodesOf(root).length).toBe(grown.params.feature.length)
  })

  it('holds them for the regression criteria', () => {
    for (const criterion of ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'] as const) {
      const est = decisionTreeRegressor({ criterion, maxDepth: 3 }).withObservables({ fit: { 'tree/search': true } })
      const fitted = est.fit({ x, y: target })
      checkSearch(fitted.observed['tree/search'])
      checkShape(fitted.observed['tree/search'], fitted.params)
      expect(fitted.observed['tree/search'].rank === null).toBe(criterion !== 'friedman_mse')
    }
  })

  it('puts each decrease at the rows the cut falls after, and NaN where no cut is allowed', () => {
    const root = watch({ maxDepth: 1, minSamplesLeaf: 9 }).fit({ x, y }).observed['tree/search']
    const scores = (root.scores === null ? [] : toArray(root.scores)) as number[][]
    const gini = (labels: number[]) =>
      1 - [0, 1, 2].reduce((s, c) => s + (labels.filter((v) => v === c).length / labels.length) ** 2, 0)
    for (let j = 0; j < D; j++) {
      for (let i = 0; i < N; i++) {
        const left = y.filter((_, r) => at(x, r, j) <= at(x, i, j))
        const right = y.filter((_, r) => at(x, r, j) > at(x, i, j))
        if (left.length < 9 || right.length < 9) expect(at(scores, i, j)).toBeNaN()
        else {
          const decrease = gini(y) - (left.length * gini(left) + right.length * gini(right)) / N
          expect(at(scores, i, j)).toBeCloseTo(decrease, 12)
        }
      }
    }
    expect([root.left?.scores, root.left?.chosen]).toEqual([null, null])
  })

  it('leaves the features it did not draw as NaN', () => {
    const root = watch({ maxFeatures: 1, maxDepth: 2 }).fit({ x, y }, { key: key(5) }).observed['tree/search']
    const scores = (root.scores === null ? [] : toArray(root.scores)) as number[][]
    const scored = [0, 1, 2].filter((j) => scores.some((row) => !Number.isNaN(row[j])))
    expect(scored).toEqual([root.chosen?.feature])
  })

  it('is written once, at the end of a run, also when the run stops early or never splits', () => {
    const search = (run: { events: readonly { type: string }[] }) =>
      run.events.filter((e) => e.type === 'message' && (e as { kind?: string }).kind === 'tree/search').length
    const s = watch({}).session({ x, y }, { mode: 'eager', steps: 2 })
    expect([s.status, search(s.run())]).toEqual(['completed', 1])
    const stopped = session(watch({}).method({ x, y }), { mode: 'live' })
    stopped.advance({ steps: 1 })
    stopped.stop?.()
    expect(search(stopped.run())).toBe(1)
    const root = watch({ maxLeafNodes: 4 }).fit({ x, y: y.map(() => 0) })
    expect([search(root.run), root.observed['tree/search'].chosen]).toEqual([1, null])
  })

  it('records nothing and keeps the same state when it is not watched', () => {
    const off = decisionTreeClassifier().session({ x, y }, { mode: 'eager' })
    expect(
      off
        .run()
        .events.map((e) => e.type)
        .filter((t) => t !== 'checkpoint'),
    ).toEqual(['run', 'end'])
    const on = watch({}).session({ x, y }, { mode: 'eager' })
    expect(on.state).toEqual(off.state)
  })

  it('is the same from a fork, which searches again the nodes it did not see', () => {
    const hyper = { maxFeatures: 1, splitter: 'random' } as const
    const whole = watch(hyper).session({ x, y }, { mode: 'eager', key: key(7) })
    const fork = whole.fork(3)
    fork.advance()
    const read = (run: typeof whole.run) => readChannel(run(), TREE_CLASSIFIER_FIT, 'tree/search')
    expect(read(fork.run)).toEqual(read(whole.run))
  })

  it('comes back from a tape saved as JSON with its types', () => {
    const fitted = watch({ categorical: [1], maxDepth: 2 }).fit({ x: codes, y })
    const root = readChannel(parseRun(exportRun(fitted.run)), TREE_CLASSIFIER_FIT, 'tree/search')
    expect(root).toEqual(fitted.observed['tree/search'])
    expect([root.rows.dtype, root.scores?.dtype, root.scores?.shape]).toEqual(['int32', 'float64', [N, D]])
    checkSearch(root)
  })
})

describe('the other channels of a tree', () => {
  it('reads each step back with its type', () => {
    const fitted = decisionTreeClassifier({ maxDepth: 2 }).withObservables({ fit: 'all' }).fit({ x, y })
    const { observed } = fitted
    const splits = observed['tree/split'].values
    expect(splits.filter((s) => !s.leaf).map((s) => (s.leaf ? -1 : s.feature))).toEqual(
      fitted.params.feature.filter((f) => f >= 0),
    )
    expect(toFlat(observed['tree/leaves'].values).at(-1)).toBe(fitted.params.left.filter((l) => l < 0).length)
    expect(observed['tree/depth'].values.dtype).toBe('int32')
    expect(toFlat(observed['eval/accuracy'].values).at(-1)).toBe(fitted.score?.({ x, y }))
    expect(observed['tree/candidates'].values[0]?.shape[1]).toBe(5)
  })

  it('gives the path and the leaf of a query, from one walk', () => {
    const fitted = decisionTreeClassifier({ maxDepth: 3 }).withObservables({ predict: 'all' }).fit({ x, y })
    const rows = holes.slice(0, 6)
    const q = fitted.query(rows)
    const path = q.observed['query/path']
    const leaf = toFlat(q.observed['query/leaf'])
    const walks = decisionPath(fitted.params, rows)
    const offsets = toFlat(path.offsets)
    expect(offsets.length).toBe(walks.length + 1)
    expect(offsets.slice(1).map((end, i) => end - (offsets[i] as number))).toEqual(walks.map((w) => w.length - 1))
    expect(toFlat(path.node)).toEqual(walks.flatMap((w) => w.slice(0, -1)))
    expect(leaf).toEqual(walks.map((w) => w.at(-1)))
    expect(leaf).toEqual(Array.from(fitted.apply(rows)))
    expect(toFlat(fitted.decisionPath(rows).nodes)).toEqual(walks.flat())
    expect(toFlat(q.predicted)).toEqual(toFlat(fitted.predict(rows)))
    const proba = fitted.predictProba?.(rows)
    expect(proba === undefined ? [] : toFlat(proba)).toEqual(toFlat(q.proba))
    // The value and the side of each test, against the tree.
    const owner = walks.flatMap((w, i) => w.slice(0, -1).map(() => i))
    expect(toFlat(path.value)).toEqual(toFlat(path.feature).map((f, t) => at(rows, owner[t] as number, f)))
    const next = walks.flatMap((w) => w.slice(1))
    expect(toFlat(path.goesLeft)).toEqual(toFlat(path.node).map((n, t) => (fitted.params.left[n] === next[t] ? 1 : 0)))
    const back = readChannel(parseRun(exportRun(q.run)), TREE_PREDICT, 'query/path')
    expect(back).toEqual(path)

    // The input is read for one walk: a query reads it as often as one decisionPath does.
    let reads = 0
    const row = [0, 0, 0]
    Object.defineProperty(row, 0, {
      enumerable: true,
      get: () => {
        reads += 1
        return 0.5
      },
    })
    fitted.decisionPath([row])
    const one = reads
    reads = 0
    const again = fitted.query([row])
    void [again.predicted, again.proba, again.observed['query/leaf']]
    expect(reads).toBe(one)
  })

  it('has no probabilities on a regressor', () => {
    const q = decisionTreeRegressor({ maxDepth: 1 }).fit({ x, y: target }).query(x.slice(0, 2))
    expect(Object.keys(q).sort()).toEqual(['observed', 'predicted', 'run'])
  })
})
