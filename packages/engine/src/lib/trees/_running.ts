/**
 * The running figures of a tree in growth that its logs report at every step: the depth, the weighted impurity of the
 * leaves and the training score. Each is what the logs have always taken from the nodes (a maximum, and sums added left
 * to right over the leaves in node order), and each figure here is bit for bit that number. They are kept from one step
 * to the next instead of being taken from every node again: a split turns one node into an internal one and appends two
 * leaves, so a sum keeps the partial sums before the node that changed and adds up only from there (the same numbers
 * added in the same order), and the sums of the regression score run over rows held flat in the order of the leaves.
 * A figure asked for any state other than the one it was last advanced to is rebuilt from the nodes, so stepping from a
 * stored state, or out of order, gives the same numbers.
 */

import { maxOf } from '../base/index.ts'

/** What the figures read of a node of a tree in growth. */
export interface RunningNode {
  /** The id of the left child, -1 for a leaf. */
  readonly left: number
  readonly depth: number
  readonly weight: number
  readonly impurity: number
  readonly rows: Int32Array
  readonly value: readonly number[]
}

/** The depth of the deepest node of each array of nodes that has been asked about. */
const DEPTHS = new WeakMap<readonly RunningNode[], number>()

/**
 * The depth of the deepest node. The nodes of a step are the nodes of the step before with one replaced and some
 * appended, so the maximum before is remembered and only the appended nodes are read.
 *
 * @param prev - The nodes before the step.
 * @param nodes - The nodes after it.
 * @returns The largest depth.
 */
export function deepest(prev: readonly RunningNode[], nodes: readonly RunningNode[]): number {
  let depth = DEPTHS.get(prev)
  if (depth === undefined) depth = maxOf(prev.map((n) => n.depth))
  for (let i = prev.length; i < nodes.length; i++) depth = Math.max(depth, nodes[i]?.depth ?? 0)
  DEPTHS.set(nodes, depth)
  return depth
}

/**
 * A sum of one term for each leaf, added in node order from zero, as `for (const n of nodes) if (n.left < 0) total +=
 * term(n)` adds it, kept from step to step. Nodes only ever turn from leaves to internal nodes and are appended, so the
 * partial sums before the node that changed are unchanged and the sum is taken again from that node on.
 */
export class OrderedSum {
  /** The term of each node: a leaf's, and 0 for an internal node (adding 0 changes no sum). */
  private terms: Float64Array = new Float64Array(16)
  /** Entry i is the sum of the terms of nodes 0 to i - 1, added in that order. */
  private before: Float64Array = new Float64Array(17)
  /** The nodes the entries describe. */
  private at: readonly RunningNode[] | undefined = undefined
  private readonly termOf: (node: RunningNode) => number

  /**
   * @param termOf - The term of a leaf.
   */
  constructor(termOf: (node: RunningNode) => number) {
    this.termOf = termOf
  }

  private reserve(n: number): void {
    if (this.terms.length >= n) return
    const size = Math.max(n, 2 * this.terms.length)
    const terms = new Float64Array(size)
    const before = new Float64Array(size + 1)
    terms.set(this.terms)
    before.set(this.before)
    this.terms = terms
    this.before = before
  }

  private termAt(node: RunningNode | undefined): number {
    return node === undefined || node.left >= 0 ? 0 : this.termOf(node)
  }

  /**
   * The sum over the leaves of `nodes`, which are `prev` with the node `id` replaced by its decided form and the nodes
   * its split gave birth to appended.
   *
   * @param prev - The nodes before the step.
   * @param nodes - The nodes after it.
   * @param id - The node decided.
   * @returns The sum.
   */
  total(prev: readonly RunningNode[], nodes: readonly RunningNode[], id: number): number {
    const n = nodes.length
    const kept = this.at === prev
    // A node decided to stay a leaf changes no term, and nothing was appended.
    if (kept && n === prev.length && (nodes[id]?.left ?? -1) < 0) {
      this.at = nodes
      return this.before[n] ?? 0
    }
    this.reserve(n)
    // The terms that changed: the node decided and the nodes appended (every node, when there is nothing to keep).
    for (let i = kept ? prev.length : 0; i < n; i++) this.terms[i] = this.termAt(nodes[i])
    if (kept) this.terms[id] = this.termAt(nodes[id])
    const first = kept ? id : 0
    let total = this.before[first] ?? 0
    for (let i = first; i < n; i++) {
      this.before[i] = total
      total += this.terms[i] ?? 0
    }
    this.before[n] = total
    this.at = nodes
    return total
  }
}

/**
 * The training R squared of a regression tree whose leaves predict their values, kept from step to step. The sums are
 * taken over the rows of the leaves in node order and the order of each leaf's rows; they are held in flat arrays of
 * that order, so a split removes one leaf's block and appends the blocks of its two children, and the sums then run
 * over contiguous numbers. The mean of the targets, and with it the total sum of squares, is taken from the rows in
 * that order again at every step, as it always was (its last bits depend on the order).
 */
export class SquaredScore {
  private w: Float64Array = new Float64Array(0)
  private y: Float64Array = new Float64Array(0)
  /** The value of the leaf each row is in. */
  private v: Float64Array = new Float64Array(0)
  /** The number of rows of each node that is a leaf, 0 for the others. */
  private len: Int32Array = new Int32Array(16)
  /** The rows held. */
  private count = 0
  private at: readonly RunningNode[] | undefined = undefined
  private readonly weights: Float64Array
  private readonly targets: Float64Array

  /**
   * @param weights - The weight of each training row.
   * @param targets - The target of each training row.
   */
  constructor(weights: Float64Array, targets: Float64Array) {
    this.weights = weights
    this.targets = targets
  }

  /** Room for `rows` more rows. */
  private room(rows: number): void {
    const need = this.count + rows
    if (this.w.length >= need) return
    const size = Math.max(need, 2 * this.w.length)
    const grown = (old: Float64Array): Float64Array => {
      const next = new Float64Array(size)
      next.set(old.subarray(0, this.count))
      return next
    }
    this.w = grown(this.w)
    this.y = grown(this.y)
    this.v = grown(this.v)
  }

  /** Append a leaf's rows after the rows held. */
  private append(id: number, node: RunningNode): void {
    const { rows } = node
    this.room(rows.length)
    if (this.len.length <= id) {
      const next = new Int32Array(Math.max(id + 1, 2 * this.len.length))
      next.set(this.len)
      this.len = next
    }
    const value = node.value[0] ?? 0
    let p = this.count
    for (let j = 0; j < rows.length; j++, p++) {
      const r = rows[j] ?? 0
      this.w[p] = this.weights[r] ?? 0
      this.y[p] = this.targets[r] ?? 0
      this.v[p] = value
    }
    this.len[id] = rows.length
    this.count = p
  }

  /**
   * The score of `nodes`, which are `prev` with the node `id` replaced by its decided form and the nodes its split gave
   * birth to appended.
   *
   * @param prev - The nodes before the step.
   * @param nodes - The nodes after it.
   * @param id - The node decided.
   * @returns The training R squared (1 when the targets have no spread).
   */
  score(prev: readonly RunningNode[], nodes: readonly RunningNode[], id: number): number {
    const n = nodes.length
    const kept = this.at === prev && (prev[id]?.left ?? 0) < 0
    if (!kept) {
      this.count = 0
      this.len.fill(0)
      for (let i = 0; i < n; i++) {
        const node = nodes[i]
        if (node !== undefined && node.left < 0) this.append(i, node)
      }
    } else if (n > prev.length) {
      // The node decided is internal now: its rows leave, the rows of its children follow the other leaves.
      let from = 0
      for (let i = 0; i < id; i++) from += this.len[i] ?? 0
      const rows = this.len[id] ?? 0
      this.w.copyWithin(from, from + rows, this.count)
      this.y.copyWithin(from, from + rows, this.count)
      this.v.copyWithin(from, from + rows, this.count)
      this.count -= rows
      this.len[id] = 0
      for (let i = prev.length; i < n; i++) {
        const node = nodes[i]
        if (node !== undefined && node.left < 0) this.append(i, node)
      }
    }
    this.at = nodes
    const { w, y, v, count } = this
    let sse = 0
    let sw = 0
    let sy = 0
    for (let p = 0; p < count; p++) {
      const wi = w[p] ?? 0
      const yi = y[p] ?? 0
      sse += wi * (yi - (v[p] ?? 0)) ** 2
      sw += wi
      sy += wi * yi
    }
    const mean = sw > 0 ? sy / sw : 0
    let sst = 0
    for (let p = 0; p < count; p++) sst += (w[p] ?? 0) * ((y[p] ?? 0) - mean) ** 2
    return sst > 0 ? 1 - sse / sst : 1
  }
}

/**
 * The accuracy of a classification tree whose leaves predict their majority class, kept from step to step: the leaves'
 * largest class weights over the leaves' weights, each added over the leaves in node order.
 */
export class MajorityScore {
  private readonly right = new OrderedSum((n) => maxOf(n.value))
  private readonly total = new OrderedSum((n) => n.weight)

  /**
   * The score of `nodes`, which are `prev` with the node `id` replaced by its decided form and the nodes its split gave
   * birth to appended.
   *
   * @param prev - The nodes before the step.
   * @param nodes - The nodes after it.
   * @param id - The node decided.
   * @returns The weighted training accuracy (0 for no weight).
   */
  score(prev: readonly RunningNode[], nodes: readonly RunningNode[], id: number): number {
    const right = this.right.total(prev, nodes, id)
    const total = this.total.total(prev, nodes, id)
    return total > 0 ? right / total : 0
  }
}
