/**
 * The split search of a tree, node by node: what the grower records when it is asked to, following the shape of the
 * tree. At each node, the training rows that reached it, a score for every cut of every feature (the splitter's own
 * numbers, placed at the rows the cut falls after), the splits by category codes, and the split chosen.
 *
 * @index structure The split search of a tree, recorded node by node.
 */

import { fromStorage, full, type Tensor } from '../tensor/index.ts'
import type { CutSink } from './criteria.ts'

/** The splits by subsets of category codes that a node scored, one entry per valid subset. */
export interface CategorySubsets {
  /** The feature of each cut `[cuts]`. */
  readonly feature: Tensor<'int32'>
  /** Where each cut's codes start in `codes`, and the total `[cuts + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The codes each cut sends left, one cut after another `[codes]`. */
  readonly codes: Tensor<'float64'>
  /** The weighted impurity decrease of each cut `[cuts]`. */
  readonly decrease: Tensor<'float64'>
  /** What the splitter ranked each cut by, when that is not the decrease (friedman_mse, gain_ratio) `[cuts]`. */
  readonly rank: Tensor<'float64'> | null
}

/** The split a node took. */
export interface ChosenCut {
  readonly feature: number
  /** Rows with a value up to the threshold go left (NaN for a split by category codes). */
  readonly threshold: number
  /** The weighted impurity decrease. */
  readonly decrease: number
  /** The codes sent left, for a split by category codes. */
  readonly categories: Tensor<'float64'> | null
}

/** One node of the split search, and the two below it. */
export interface SplitSearchNode {
  /** The training rows that reached the node `[n]`. */
  readonly rows: Tensor<'int32'>
  /**
   * The weighted impurity decrease of cutting just above each row's value of each feature `[n, features]`, in the
   * order of `rows`. NaN where there is no such cut: the leaf limits refuse it, the value is the largest, the value is
   * missing, the feature was not drawn at this node, the random splitter drew its cut elsewhere, or the feature is split
   * by category codes (see `subsets`). `null` when the node was not searched.
   */
  readonly scores: Tensor<'float64'> | null
  /** What the splitter ranked those cuts by, when that is not the decrease (friedman_mse, gain_ratio). */
  readonly rank: Tensor<'float64'> | null
  /** The splits by category codes scored here, or `null` when there were none. */
  readonly subsets: CategorySubsets | null
  /**
   * The split taken, or `null` at a leaf. A leaf can still have scored cuts: none was worth taking
   * (`minImpurityDecrease`), or best-first growth searched it and the leaf limit was reached first.
   */
  readonly chosen: ChosenCut | null
  readonly left: SplitSearchNode | null
  readonly right: SplitSearchNode | null
}

/** One node's scores as the grower keeps them in its state (plain arrays, so a checkpoint holds them). */
export interface NodeScores {
  readonly decrease: Float64Array
  readonly rank?: Float64Array
  readonly subsets?: {
    readonly feature: readonly number[]
    readonly codes: readonly (readonly number[])[]
    readonly decrease: readonly number[]
    readonly rank: readonly number[]
  }
}

/**
 * The record of one node's search: a sink to hand to `searchSplits`, and what it was told. A cut scored twice (missing
 * values on either side) keeps the better rank, the first on a tie, as the splitter does.
 *
 * @param rows - The node's rows.
 * @param nFeatures - The number of features.
 * @param ranked - Whether the criterion ranks cuts by another number than their decrease.
 * @returns The sink and the scores it has collected.
 * @example
 * ```ts
 * import { nodeSearch } from 'omai-engine/trees'
 * const record = nodeSearch(Int32Array.of(4, 7), 1, false)
 * record.sink.at([4])
 * record.sink.scored(0, undefined, 0.5, 0.5)
 * Array.from(record.scores().decrease) // => [0.5, Number.NaN]
 * ```
 */
export function nodeSearch(
  rows: Int32Array,
  nFeatures: number,
  ranked: boolean,
): { readonly sink: CutSink; scores(): NodeScores } {
  const decrease = full([rows.length * nFeatures], Number.NaN).data as Float64Array
  const rank = full([rows.length * nFeatures], Number.NaN).data as Float64Array
  const position = new Map<number, number>()
  for (let i = 0; i < rows.length; i++) position.set(rows[i] as number, i)
  const subsets = new Map<string, { feature: number; codes: readonly number[]; decrease: number; rank: number }>()
  let at: ArrayLike<number> = []
  const sink: CutSink = {
    at: (cut) => {
      at = cut
    },
    scored: (feature, categories, gain, score) => {
      if (categories !== undefined) {
        const id = `${feature}:${categories.join(',')}`
        const seen = subsets.get(id)
        if (seen === undefined || score > seen.rank)
          subsets.set(id, { feature, codes: categories, decrease: gain, rank: score })
        return
      }
      for (let i = 0; i < at.length; i++) {
        const cell = (position.get(at[i] as number) as number) * nFeatures + feature
        const seen = rank[cell] as number
        if (!Number.isNaN(seen) && score <= seen) continue
        rank[cell] = score
        decrease[cell] = gain
      }
    },
  }
  return {
    sink,
    scores: () => {
      const cuts = [...subsets.values()]
      return {
        decrease,
        ...(ranked ? { rank } : {}),
        ...(cuts.length === 0
          ? {}
          : {
              subsets: {
                feature: cuts.map((c) => c.feature),
                codes: cuts.map((c) => c.codes),
                decrease: cuts.map((c) => c.decrease),
                rank: cuts.map((c) => c.rank),
              },
            }),
      }
    },
  }
}

/** What {@link searchTree} reads of a grown node. */
export interface SearchedNode {
  readonly rows: Int32Array
  readonly left: number
  readonly right: number
  readonly search?: NodeScores
  readonly split?: {
    readonly feature: number
    readonly threshold: number
    readonly decrease: number
    readonly categories?: readonly number[]
  }
}

const float64s = (values: readonly number[]): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), [values.length], 'float64')

const int32s = (values: ArrayLike<number>): Tensor<'int32'> =>
  fromStorage(Int32Array.from(values), [values.length], 'int32')

function subsetsOf(scores: NodeScores, ranked: boolean): CategorySubsets | null {
  const s = scores.subsets
  if (s === undefined) return null
  const offsets = [0]
  for (const codes of s.codes) offsets.push((offsets[offsets.length - 1] as number) + codes.length)
  return {
    feature: int32s(s.feature),
    offsets: int32s(offsets),
    codes: float64s(s.codes.flat()),
    decrease: float64s(s.decrease),
    rank: ranked ? float64s(s.rank) : null,
  }
}

/**
 * The tree of the split search from the nodes of a grown (or partly grown) tree, the root first. A node that was split
 * has its two children; one that was not, or still waits to be, is a leaf.
 *
 * @param nodes - The grower's nodes, by birth id.
 * @param nFeatures - The number of features.
 * @returns The root.
 * @example
 * ```ts
 * import { searchTree } from 'omai-engine/trees'
 * const root = searchTree([{ rows: Int32Array.of(0, 1), left: -1, right: -1 }], 1)
 * ;[root.scores, root.chosen, root.rows.shape] // => [null, null, [2]]
 * ```
 */
export function searchTree(nodes: readonly SearchedNode[], nFeatures: number): SplitSearchNode {
  const build = (id: number): SplitSearchNode => {
    const node = nodes[id] as SearchedNode
    const { search } = node
    const split = node.left >= 0 ? node.split : undefined
    const n = node.rows.length
    const ranked = search?.rank !== undefined
    return {
      rows: int32s(node.rows),
      scores: search === undefined ? null : fromStorage(search.decrease.slice(), [n, nFeatures], 'float64'),
      rank: search?.rank === undefined ? null : fromStorage(search.rank.slice(), [n, nFeatures], 'float64'),
      subsets: search === undefined ? null : subsetsOf(search, ranked),
      chosen:
        split === undefined
          ? null
          : {
              feature: split.feature,
              threshold: split.categories === undefined ? split.threshold : Number.NaN,
              decrease: split.decrease,
              categories: split.categories === undefined ? null : float64s(split.categories),
            },
      left: split === undefined ? null : build(node.left),
      right: split === undefined ? null : build(node.right),
    }
  }
  return build(0)
}
