// The running figures of a tree in growth against the sums they stand for, taken from the nodes each time in the order
// the logs always took them: equal to the last bit, whether the steps are followed, skipped or taken from another state.
import { describe, expect, it } from 'vitest'
import { maxOf } from '../base/index.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { deepest, MajorityScore, OrderedSum, type RunningNode, SquaredScore } from './_running.ts'

/** A node of a tree in growth, as far as the figures read it. */
interface Node extends RunningNode {
  readonly left: number
  readonly rows: Int32Array
}

interface World {
  readonly w: Float64Array
  readonly y: Float64Array
  readonly totalWeight: number
}

/** Rows with weights and targets of odd magnitudes, so that the order of a sum changes its last bits. */
function world(seed: number, n: number): World {
  const u = toFlat(uniform(key(seed), [2 * n]))
  const w = Float64Array.from({ length: n }, (_, i) => 0.1 + 10 ** (4 * (u[i] ?? 0) - 2))
  const y = Float64Array.from({ length: n }, (_, i) => (u[n + i] ?? 0) * 10 ** (3 * (u[i] ?? 0)) - 3)
  return { w, y, totalWeight: w.reduce((a, b) => a + b, 0) }
}

/** A node over some rows: its weight, a value (the mean, or the class weights) and an impurity. */
function nodeOver(world: World, rows: Int32Array, depth: number, noise: number, classes: number): Node {
  let weight = 0
  let sum = 0
  for (const r of rows) {
    weight += world.w[r] ?? 0
    sum += (world.w[r] ?? 0) * (world.y[r] ?? 0)
  }
  const value =
    classes === 0
      ? [sum / weight]
      : Array.from({ length: classes }, (_, c) =>
          rows.reduce((a, r) => a + (Math.floor(Math.abs(world.y[r] ?? 0)) % classes === c ? (world.w[r] ?? 0) : 0), 0),
        )
  return { left: -1, depth, weight, impurity: noise, rows, value }
}

/** One step: split the leaf `id` at a point of its rows, the children appended; the nodes are a new array. */
function split(world: World, nodes: readonly Node[], id: number, noise: readonly number[], classes: number): Node[] {
  const node = nodes[id] as Node
  const cut = 1 + Math.floor((noise[0] ?? 0) * (node.rows.length - 1))
  const next = [...nodes]
  const at = next.length
  next.push(
    nodeOver(world, node.rows.slice(0, cut), node.depth + 1, noise[1] ?? 0, classes),
    nodeOver(world, node.rows.slice(cut), node.depth + 1, noise[2] ?? 0, classes),
  )
  next[id] = { ...node, left: at }
  return next
}

/** The leaves in node order, as the logs took them. */
const leavesOf = (nodes: readonly Node[]): Node[] => nodes.filter((n) => n.left < 0)

function impurityOf(world: World, nodes: readonly Node[]): number {
  let total = 0
  for (const n of nodes) if (n.left < 0) total += (n.weight / world.totalWeight) * n.impurity
  return total
}

function accuracyOf(nodes: readonly Node[]): number {
  let right = 0
  let total = 0
  for (const n of leavesOf(nodes)) {
    right += maxOf(n.value)
    total += n.weight
  }
  return total > 0 ? right / total : 0
}

function r2Of(world: World, nodes: readonly Node[]): number {
  let sse = 0
  let sst = 0
  let sw = 0
  let sy = 0
  for (const n of leavesOf(nodes)) {
    for (const r of n.rows) {
      const w = world.w[r] ?? 0
      const yv = world.y[r] ?? 0
      sse += w * (yv - (n.value[0] ?? 0)) ** 2
      sw += w
      sy += w * yv
    }
  }
  const mean = sw > 0 ? sy / sw : 0
  for (const n of leavesOf(nodes)) for (const r of n.rows) sst += (world.w[r] ?? 0) * ((world.y[r] ?? 0) - mean) ** 2
  return sst > 0 ? 1 - sse / sst : 1
}

/** A random walk of splits: the leaf split each step is drawn from the leaves with at least two rows. */
function walk(seed: number, n: number, steps: number, classes: number) {
  const w = world(seed, n)
  const draws = toFlat(uniform(key(seed + 1), [steps, 4]))
  const root = nodeOver(
    w,
    Int32Array.from({ length: n }, (_, i) => i),
    0,
    0.5,
    classes,
  )
  const history: { readonly nodes: Node[]; readonly id: number }[] = [{ nodes: [root], id: 0 }]
  for (let t = 0; t < steps; t++) {
    const prev = history[t]?.nodes as Node[]
    const splittable = prev.map((nd, i) => (nd.left < 0 && nd.rows.length > 1 ? i : -1)).filter((i) => i >= 0)
    if (splittable.length === 0) break
    const id = splittable[Math.floor((draws[4 * t + 3] ?? 0) * splittable.length)] as number
    history.push({
      nodes: split(w, prev, id, [draws[4 * t] ?? 0, draws[4 * t + 1] ?? 0, draws[4 * t + 2] ?? 0], classes),
      id,
    })
  }
  return { world: w, history }
}

const same = (a: number, b: number): void => expect(Object.is(a, b), `${a} against ${b}`).toBe(true)

describe('the running figures of a tree in growth', () => {
  it.each([1, 2, 3])('follow every step: the depth, the impurity, the accuracy and the R squared (seed %i)', (seed) => {
    for (const classes of [0, 3]) {
      const { world: w, history } = walk(seed, 70, 200, classes)
      const impurity = new OrderedSum((n) => (n.weight / w.totalWeight) * n.impurity)
      const majority = new MajorityScore()
      const squared = new SquaredScore(w.w, w.y)
      for (let t = 1; t < history.length; t++) {
        const prev = history[t - 1]?.nodes as Node[]
        const { nodes, id } = history[t] as { nodes: Node[]; id: number }
        same(deepest(prev, nodes), maxOf(nodes.map((n) => n.depth)))
        same(impurity.total(prev, nodes, id), impurityOf(w, nodes))
        if (classes > 0) same(majority.score(prev, nodes, id), accuracyOf(nodes))
        else same(squared.score(prev, nodes, id), r2Of(w, nodes))
      }
    }
  })

  it('skip steps, start from the middle, go back and branch: a figure is rebuilt where it is not current', () => {
    const { world: w, history } = walk(7, 90, 250, 0)
    const impurity = new OrderedSum((n) => (n.weight / w.totalWeight) * n.impurity)
    const squared = new SquaredScore(w.w, w.y)
    const at = (t: number): void => {
      const prev = history[t - 1]?.nodes as Node[]
      const { nodes, id } = history[t] as { nodes: Node[]; id: number }
      same(deepest(prev, nodes), maxOf(nodes.map((n) => n.depth)))
      same(impurity.total(prev, nodes, id), impurityOf(w, nodes))
      same(squared.score(prev, nodes, id), r2Of(w, nodes))
    }
    // Every third step, then the steps in between, then backwards, then one step twice.
    for (let t = 3; t < history.length; t += 3) at(t)
    for (let t = 1; t < history.length; t++) at(t)
    for (let t = history.length - 1; t >= 1; t -= 2) at(t)
    at(40)
    at(40)
    at(41)
    at(40)
    // A branch: another split of the same nodes.
    const prev = history[60]?.nodes as Node[]
    const other = split(
      w,
      prev,
      prev.findIndex((n) => n.left < 0 && n.rows.length > 1),
      [0.3, 0.6, 0.9],
      0,
    )
    const id = prev.findIndex((n, i) => n.left < 0 && n.rows.length > 1 && other[i]?.left !== n.left)
    same(squared.score(prev, other, id), r2Of(w, other))
    same(impurity.total(prev, other, id), impurityOf(w, other))
    at(61)
  })

  it('the data tell an order of addition from another: the sum of the same leaves backwards differs at some step', () => {
    const { world: w, history } = walk(1, 70, 200, 0)
    let differing = 0
    for (const { nodes } of history) {
      const terms = nodes.filter((n) => n.left < 0).map((n) => (n.weight / w.totalWeight) * n.impurity)
      const forwards = terms.reduce((a, b) => a + b, 0)
      const backwards = terms.reduceRight((a, b) => a + b, 0)
      if (!Object.is(forwards, backwards)) differing++
    }
    expect(differing).toBeGreaterThan(10)
  })

  it('a node decided to stay a leaf changes no figure', () => {
    const { world: w, history } = walk(9, 40, 30, 3)
    const majority = new MajorityScore()
    const impurity = new OrderedSum((n) => (n.weight / w.totalWeight) * n.impurity)
    const { nodes, id } = history.at(-1) as { nodes: Node[]; id: number }
    const prev = history.at(-2)?.nodes as Node[]
    same(majority.score(prev, nodes, id), accuracyOf(nodes))
    same(impurity.total(prev, nodes, id), impurityOf(w, nodes))
    const leaf = nodes.findIndex((n) => n.left < 0)
    const again = [...nodes]
    again[leaf] = { ...(nodes[leaf] as Node) }
    same(majority.score(nodes, again, leaf), accuracyOf(again))
    same(impurity.total(nodes, again, leaf), impurityOf(w, again))
  })
})
