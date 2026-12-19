/**
 * Rules from a tree ensemble in the manner of inTrees (Deng 2019, "Interpreting tree ensembles with inTrees"):
 * `harvestConditions` reads the condition of every node down to a depth from every tree (`nodeRegions` as literals), and
 * `ensembleRuleList` measures each on the rows (rows covered, majority class of a target among them, error), prunes each
 * by leave-one-out with a relative decay, drops duplicates, and summarises the rest into an ordered rule list by inTrees'
 * simplified tree ensemble learner (smallest error on the rows left, ties to the larger cover and then the shorter rule,
 * stopping when the default rule is as good). The target is the labels (a classifier of the data) or the ensemble's own
 * votes (an explanation of the ensemble). The scans over the pool use raw row masks as the rest of this domain does
 * (`coverageOf`): per-rule loops over small buffers, where tensor ops would cost far more than the arithmetic.
 */

import { OmaiError } from '../base/index.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { encodeLabels, matrixView, targetVector } from '../estimator/validation.ts'
import { type TensorLike, toFlat, toVector } from '../tensor/index.ts'
import { type FittedTree, isLeaf, nodeRegions, predictTree } from '../trees/index.ts'
import { coverageOf, type Literal, type RuleModel } from './rule.ts'

/** A condition measured on rows: the rows it covers, their majority class and the error of that class among them. */
export type MeasuredCondition = {
  readonly literals: Literal[]
  /** Rows covered. */
  readonly covered: number
  /** The share of all rows covered. */
  readonly frequency: number
  /** The majority class value of the target among the covered rows (ties to the smaller class). */
  readonly label: number
  /** The share of covered rows of another class (1 when none is covered). */
  readonly error: number
}

/** A rule of the summarised list, with what it captures: the share of all rows it is the first to cover, and its error on them. */
export type ListedRule = {
  readonly literals: Literal[]
  /** The class value the rule predicts. */
  readonly label: number
  readonly captured: number
  readonly error: number
}

/** The ordered rule list of {@link ensembleRuleList}. */
export type EnsembleRuleList = {
  /** The list as a rule model (rule labels are indices into `classes`), so `predictCounts` applies it. */
  readonly model: RuleModel
  readonly rules: ListedRule[]
  /** The class value of the default rule. */
  readonly defaultLabel: number
  /** The distinct pruned conditions the list was summarised from. */
  readonly pool: MeasuredCondition[]
}

/** Options of {@link ensembleRuleList}. */
export type EnsembleRuleListOptions = {
  /** What the rules should match: the data's labels (default), the ensemble's majority vote, or a vector of classes. */
  readonly target?: 'labels' | 'ensemble' | TensorLike
  /** The deepest node whose condition is harvested (default 3; the root has depth 0 and no condition). */
  readonly maxDepth?: number
  /** A literal is dropped when the relative rise of the error, `(E_without - E) / max(E, 1e-6)`, is below this (default 0.05). */
  readonly decay?: number
  /** Conditions covering a smaller share of all rows are dropped (default 0). */
  readonly minFrequency?: number
  /** A rule must cover at least this share of all rows among the rows not yet covered (default 0). */
  readonly minCoverage?: number
  /** The most rules in the list (default 100). */
  readonly maxRules?: number
}

/**
 * The condition of every non-root node at depth at most `maxDepth` of every tree, as literals: a finite lower end of the
 * node's region is `>`, a finite upper end `<=`, feature by feature.
 *
 * @param trees - Fitted trees with numeric splits.
 * @param maxDepth - The deepest node to take (depth 1 is a root's child).
 * @returns The conditions, tree by tree in node order.
 * @throws OmaiError with code `value` for a tree with a categorical split.
 * @concept rule-extraction
 * @index function Node conditions of an ensemble's trees as literal lists.
 * @example
 * ```ts
 * import { harvestConditions } from 'omai-engine/rules'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const tree = decisionTreeClassifier({ maxDepth: 1 }).fit({ x: [[0], [1], [2], [3]], y: [0, 0, 1, 1] }).params
 * harvestConditions([tree], 1).map((c) => c.map((l) => [l.op, l.value])) // => [[['<=', 1.5]], [['>', 1.5]]]
 * ```
 */
export function harvestConditions(trees: readonly FittedTree[], maxDepth: number): Literal[][] {
  const out: Literal[][] = []
  for (const tree of trees) {
    if (tree.categories.some((c) => c.length > 0))
      throw new OmaiError('value', 'harvestConditions: categorical splits are not supported')
    const regions = nodeRegions(tree)
    const depth = new Int32Array(tree.left.length)
    // A child is made after its parent, so one pass in node order gives the depths.
    for (let i = 0; i < tree.left.length; i++) {
      if (isLeaf(tree, i)) continue
      depth[tree.left[i] ?? 0] = (depth[i] ?? 0) + 1
      depth[tree.right[i] ?? 0] = (depth[i] ?? 0) + 1
    }
    for (let i = 1; i < tree.left.length; i++) {
      const region = regions[i]
      if (region === undefined || (depth[i] ?? 0) > maxDepth) continue
      const literals: Literal[] = []
      region.lower.forEach((value, feature) => {
        if (Number.isFinite(value)) literals.push({ feature, op: '>', value })
      })
      region.upper.forEach((value, feature) => {
        if (Number.isFinite(value)) literals.push({ feature, op: '<=', value })
      })
      out.push(literals)
    }
  }
  return out
}

/** The rows and the target the stages read. */
type Table = {
  readonly data: Float64Array
  readonly d: number
  readonly n: number
  readonly classes: readonly number[]
  readonly codes: Int32Array
}

function measure(literals: readonly Literal[], t: Table): MeasuredCondition {
  const mask = coverageOf(literals, t.data, t.d)
  const counts = new Float64Array(t.classes.length)
  let covered = 0
  for (let i = 0; i < t.n; i++) {
    if (mask[i] === 1) {
      covered++
      counts[t.codes[i] ?? 0] = (counts[t.codes[i] ?? 0] ?? 0) + 1
    }
  }
  let best = 0
  for (let c = 1; c < counts.length; c++) if ((counts[c] ?? 0) > (counts[best] ?? 0)) best = c
  return {
    literals: [...literals],
    covered,
    frequency: covered / Math.max(1, t.n),
    label: t.classes[best] ?? 0,
    error: covered === 0 ? 1 : 1 - (counts[best] ?? 0) / covered,
  }
}

/** The leave-one-out pruning of one condition, last literal first (see the module comment). */
function prune(literals: readonly Literal[], t: Table, decay: number): Literal[] {
  let current = [...literals]
  let e0 = measure(current, t).error
  for (let k = current.length - 1; k >= 0 && current.length > 1; k--) {
    const without = current.filter((_, j) => j !== k)
    const e = measure(without, t).error
    if ((e - e0) / Math.max(e0, 1e-6) < decay) {
      current = without
      e0 = e
    }
  }
  return current
}

/** A key of a condition that does not depend on the order of its literals. */
function conditionKey(literals: readonly Literal[]): string {
  return literals
    .map((l) => `${l.feature}${l.op}${l.value}`)
    .sort()
    .join('&')
}

/** inTrees' simplified tree ensemble learner over a pool of measured conditions. */
function summarise(
  pool: readonly MeasuredCondition[],
  t: Table,
  options: { readonly minCoverage: number; readonly maxRules: number },
): { model: RuleModel; rules: ListedRule[]; defaultLabel: number } {
  const { n, classes } = t
  const k = classes.length
  const minRows = Math.max(1, Math.ceil(options.minCoverage * n - 1e-9))
  const masks = pool.map((c) => coverageOf(c.literals, t.data, t.d))
  const active = new Uint8Array(n).fill(1)
  let left = n
  const countsOf = (mask: Uint8Array | null): Float64Array => {
    const counts = new Float64Array(k)
    for (let i = 0; i < n; i++) {
      if (active[i] === 1 && (mask === null || mask[i] === 1))
        counts[t.codes[i] ?? 0] = (counts[t.codes[i] ?? 0] ?? 0) + 1
    }
    return counts
  }
  const best = (counts: Float64Array): number => {
    let b = 0
    for (let c = 1; c < k; c++) if ((counts[c] ?? 0) > (counts[b] ?? 0)) b = c
    return b
  }
  const rules: ListedRule[] = []
  const modelRules: RuleModel['rules'] = []
  while (left > 0 && rules.length < options.maxRules) {
    const defaultCounts = countsOf(null)
    const defaultError = 1 - (defaultCounts[best(defaultCounts)] ?? 0) / left
    let pick = -1
    let pickCovered = 0
    let pickError = Number.POSITIVE_INFINITY
    let pickLabel = 0
    for (const [index, condition] of pool.entries()) {
      const counts = countsOf(masks[index] ?? null)
      let covered = 0
      for (const v of counts) covered += v
      if (covered < minRows) continue
      const label = best(counts)
      const error = 1 - (counts[label] ?? 0) / covered
      const tied = Math.abs(error - pickError) <= 1e-12
      const better =
        error < pickError - 1e-12 ||
        (tied &&
          (covered > pickCovered ||
            (covered === pickCovered && condition.literals.length < (pool[pick]?.literals.length ?? 0))))
      if (better) {
        pick = index
        pickCovered = covered
        pickError = error
        pickLabel = label
      }
    }
    // The default rule covers every row left, so it wins any tie in error.
    if (pick < 0 || defaultError <= pickError + 1e-12) break
    const chosen = pool[pick] as MeasuredCondition
    const counts = countsOf(masks[pick] ?? null)
    rules.push({
      literals: chosen.literals,
      label: classes[pickLabel] ?? 0,
      captured: pickCovered / n,
      error: pickError,
    })
    modelRules.push({ literals: chosen.literals, label: pickLabel, counts: Array.from(counts) })
    const mask = masks[pick] as Uint8Array
    for (let i = 0; i < n; i++) {
      if (active[i] === 1 && mask[i] === 1) {
        active[i] = 0
        left--
      }
    }
  }
  // With no row left the default takes the majority class of all rows (inTrees).
  const defaultCounts = left === 0 ? new Float64Array(k) : countsOf(null)
  if (left === 0) for (let i = 0; i < n; i++) defaultCounts[t.codes[i] ?? 0] = (defaultCounts[t.codes[i] ?? 0] ?? 0) + 1
  return {
    model: {
      kind: 'list',
      classes: [...classes],
      nFeatures: t.d,
      rules: modelRules,
      defaultCounts: Array.from(defaultCounts),
    },
    rules,
    defaultLabel: classes[best(defaultCounts)] ?? 0,
  }
}

/** The majority vote of the trees on the rows, ties to the smaller class. */
function ensembleVotes(trees: readonly FittedTree[], x: TensorLike, n: number): Float64Array {
  const predictions = trees.map((tree) => toFlat(predictTree(tree, x)))
  const classes = [...new Set(predictions.flatMap((p) => Array.from(p)))].sort((a, b) => a - b)
  const votes = new Float64Array(n * classes.length)
  for (const p of predictions) {
    for (let i = 0; i < n; i++) {
      const c = classes.indexOf(p[i] ?? Number.NaN)
      votes[i * classes.length + c] = (votes[i * classes.length + c] ?? 0) + 1
    }
  }
  return Float64Array.from({ length: n }, (_, i) => {
    let b = 0
    for (let c = 1; c < classes.length; c++)
      if ((votes[i * classes.length + c] ?? 0) > (votes[i * classes.length + b] ?? 0)) b = c
    return classes[b] ?? 0
  })
}

/**
 * An ordered rule list from a tree ensemble (inTrees, Deng 2019): harvest the condition of every node down to
 * `maxDepth`, measure each on the rows against the target, prune each by leave-one-out (a literal goes when dropping it
 * raises the error by less than `decay` relatively, last literal first), drop duplicates and conditions rarer than
 * `minFrequency`, and summarise the pool into a list by inTrees' learner: repeatedly append the condition with the
 * smallest error on the rows not yet covered (ties to the larger cover, then the shorter rule), remove the rows it
 * covers, and stop when the default rule (the majority of the rows left) is as good. With `target: 'ensemble'` the list
 * imitates the ensemble's vote (an explanation of it); with the labels it is a classifier of the data.
 *
 * @param trees - Fitted classification trees with numeric splits (a forest's `params.trees`, say).
 * @param data - The rows (`x`) and, for the default target, the labels (`y`).
 * @param options - The target, `maxDepth` (3), `decay` (0.05), `minFrequency` (0), `minCoverage` (0), `maxRules` (100).
 * @returns The rule model, each rule with what it captures, the default's class, and the pool.
 * @throws OmaiError with code `value` for no trees or no rows, a target of the wrong length, or a categorical split.
 * @concept rule-extraction
 * @index function inTrees: an ordered rule list from the conditions of a tree ensemble.
 * @example
 * ```ts
 * import { ensembleRuleList } from 'omai-engine/rules'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const x = [[0, 5], [1, 2], [2, 7], [3, 1], [4, 6], [5, 3]]
 * const y = [0, 0, 0, 1, 1, 1]
 * const tree = decisionTreeClassifier({ maxDepth: 2 }).fit({ x, y }).params
 * const list = ensembleRuleList([tree], { x, y })
 * list.rules.map((r) => [r.label, r.captured, r.error]) // => [[0, 0.5, 0]]
 * list.defaultLabel // => 1
 * ```
 */
export function ensembleRuleList(
  trees: readonly FittedTree[],
  data: LearnData,
  options: EnsembleRuleListOptions = {},
): EnsembleRuleList {
  const { table, pool } = poolOf(trees, data, options, 'ensembleRuleList')
  const list = summarise(pool, table, { minCoverage: options.minCoverage ?? 0, maxRules: options.maxRules ?? 100 })
  return { ...list, pool }
}

/**
 * {@link ensembleRuleList} at several minimum coverages from one harvest: the conditions are read, measured and pruned
 * once, and only the list is summarised again for each coverage.
 *
 * @param trees - Fitted classification trees with numeric splits.
 * @param data - The rows (`x`) and, for the default target, the labels (`y`).
 * @param minCoverages - The values of `minCoverage`, one list for each.
 * @param options - The other options of {@link ensembleRuleList}.
 * @returns The lists, in the order of `minCoverages`, sharing one pool.
 * @throws OmaiError with code `value` as {@link ensembleRuleList} does.
 * @concept rule-extraction
 * @index function inTrees rule lists at several minimum coverages from one harvest.
 * @example
 * ```ts
 * import { ensembleRuleLists } from 'omai-engine/rules'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const x = [[0, 5], [1, 2], [2, 7], [3, 1], [4, 6], [5, 3]]
 * const y = [0, 0, 0, 1, 1, 1]
 * const tree = decisionTreeClassifier({ maxDepth: 2 }).fit({ x, y }).params
 * ensembleRuleLists([tree], { x, y }, [0, 0.9]).map((list) => list.rules.length) // => [1, 0]
 * ```
 */
export function ensembleRuleLists(
  trees: readonly FittedTree[],
  data: LearnData,
  minCoverages: TensorLike,
  options: Omit<EnsembleRuleListOptions, 'minCoverage'> = {},
): EnsembleRuleList[] {
  const minCoveragesFlat = toVector(minCoverages, 'ensembleRuleLists')
  const { table, pool } = poolOf(trees, data, options, 'ensembleRuleLists')
  const maxRules = options.maxRules ?? 100
  return minCoveragesFlat.map((minCoverage) => ({ ...summarise(pool, table, { minCoverage, maxRules }), pool }))
}

/** The rows and target, and the distinct pruned conditions of the trees measured on them. */
function poolOf(
  trees: readonly FittedTree[],
  data: LearnData,
  options: EnsembleRuleListOptions,
  who: string,
): { readonly table: Table; readonly pool: MeasuredCondition[] } {
  if (trees.length === 0) throw new OmaiError('value', `${who}: needs at least one tree`)
  const view = matrixView(data.x, who)
  const choice = options.target ?? 'labels'
  const target: ArrayLike<number> =
    choice === 'labels'
      ? targetVector(data.y ?? [], who, view.n)
      : choice === 'ensemble'
        ? ensembleVotes(trees, data.x, view.n)
        : targetVector(choice, who, view.n)
  const { classes, codes } = encodeLabels(Array.from(target), who)
  const table: Table = { data: view.data, d: view.d, n: view.n, classes, codes }
  const decay = options.decay ?? 0.05
  const minFrequency = options.minFrequency ?? 0
  const seen = new Set<string>()
  const pool: MeasuredCondition[] = []
  for (const literals of harvestConditions(trees, options.maxDepth ?? 3)) {
    const pruned = prune(literals, table, decay)
    const key = conditionKey(pruned)
    if (seen.has(key)) continue
    seen.add(key)
    const measured = measure(pruned, table)
    if (measured.covered > 0 && measured.frequency >= minFrequency) pool.push(measured)
  }
  return { table, pool }
}
