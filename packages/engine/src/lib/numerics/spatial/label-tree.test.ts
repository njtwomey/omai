import { describe, expect, it } from 'vitest'
import { Generator, key, keyFromPath } from '../../random/index.ts'
import { div, norm, primalOf, reshape, type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { type BeamTarget, beamSearch, type LabelTree, labelTree } from './label-tree.ts'

/** Unit vectors for labels in topics: a prototype per topic plus noise, normalised. */
function topicVectors(topics: number, perTopic: number, d: number, noise: number, seed: number): Tensor {
  const g = new Generator(keyFromPath(seed, 0))
  const protos = primalOf(g.normal([topics, d]))
  const jitter = primalOf(g.normal([topics * perTopic, d]))
  const flatProtos = toFlat(protos)
  const flatJitter = toFlat(jitter)
  const rows = Float64Array.from(flatJitter, (v, i) => {
    const row = Math.floor(i / d)
    const topic = row % topics
    return (flatProtos[topic * d + (i % d)] ?? 0) + noise * v
  })
  const raw = reshape(rows, [topics * perTopic, d])
  return primalOf(div(raw, norm(raw, 2, 1, true)))
}

const leavesOf = (tree: LabelTree): number[][] =>
  tree.nodes.filter((node) => node.children === null).map((node) => [...node.labels])

describe('labelTree', () => {
  const vectors = topicVectors(8, 16, 6, 0.25, 1)
  const tree = labelTree(vectors, { leafSize: 8, key: key(3) })

  it('puts every label in exactly one leaf and cuts each node into halves that differ by at most one', () => {
    const leaves = leavesOf(tree)
    expect(leaves.flat().sort((a, b) => a - b)).toEqual(Array.from({ length: 128 }, (_, i) => i))
    for (const node of tree.nodes) {
      if (node.children === null) {
        expect(node.labels.length).toBeLessThanOrEqual(8)
        continue
      }
      const [left, right] = node.children.map((c) => tree.nodes[c])
      expect(Math.abs((left?.labels.length ?? 0) - (right?.labels.length ?? 0))).toBeLessThanOrEqual(1)
      expect([...(left?.labels ?? []), ...(right?.labels ?? [])].sort((a, b) => a - b)).toEqual(
        [...node.labels].sort((a, b) => a - b),
      )
      expect(left?.depth).toBe(node.depth + 1)
    }
    // 128 labels, leaves of 8: sixteen leaves at depth 4.
    expect(leaves.length).toBe(16)
    expect(Math.max(...tree.nodes.map((node) => node.depth))).toBe(4)
    expect(tree.nodes[0]?.id).toBe(0)
  })

  it('gives each node the unit mean of its label vectors, and the same rows in centres', () => {
    const v = toArray(vectors) as number[][]
    const c = toArray(tree.centres) as number[][]
    tree.nodes.forEach((node, i) => {
      const mean = (v[0] ?? []).map(
        (_, j) => node.labels.reduce((s, l) => s + (v[l]?.[j] ?? 0), 0) / node.labels.length,
      )
      const length = Math.hypot(...mean)
      const centre = toArray(node.centre) as number[]
      centre.forEach((x, j) => {
        expect(x).toBeCloseTo((mean[j] ?? 0) / length, 12)
        expect(c[i]?.[j]).toBeCloseTo(x, 12)
      })
    })
  })

  it('handles a label count that is not a multiple of the leaf size, and one leaf', () => {
    const odd = labelTree(topicVectors(3, 13, 4, 0.3, 2), { leafSize: 5, key: key(1) })
    const leaves = leavesOf(odd)
    expect(leaves.flat().sort((a, b) => a - b)).toEqual(Array.from({ length: 39 }, (_, i) => i))
    expect(Math.max(...leaves.map((l) => l.length))).toBeLessThanOrEqual(5)
    expect(Math.max(...odd.nodes.map((node) => node.depth))).toBe(Math.ceil(Math.log2(39 / 5)))
    const single = labelTree(topicVectors(2, 3, 3, 0.3, 2), { leafSize: 100, key: key(1) })
    expect(single.nodes.length).toBe(1)
    expect(single.nodes[0]?.children).toBeNull()
  })

  it('is the same tree for the same key, and groups the labels of a topic together', () => {
    const again = labelTree(vectors, { leafSize: 8, key: key(3) })
    expect(leavesOf(again)).toEqual(leavesOf(tree))
    // Labels of topic t are the rows i with i % 8 = t. How many of a leaf's labels share its commonest topic.
    const pure = leavesOf(tree).map((leaf) => {
      const counts = new Map<number, number>()
      for (const l of leaf) counts.set(l % 8, (counts.get(l % 8) ?? 0) + 1)
      return Math.max(...counts.values())
    })
    const purity = pure.reduce((a, b) => a + b, 0) / 128
    expect(purity).toBeGreaterThan(0.75)
  })

  it('refuses a bad leaf size and bad vectors', () => {
    expect(() => labelTree(vectors, { leafSize: 0, key: key(0) })).toThrow(/leafSize/)
    expect(() => labelTree([1, 2, 3], { key: key(0) })).toThrow(/\[L, d\]/)
  })
})

describe('beamSearch', () => {
  const vectors = topicVectors(8, 16, 6, 0.25, 1)
  const tree = labelTree(vectors, { leafSize: 8, key: key(3) })
  const L = 128
  const leaves = leavesOf(tree).length
  const g = new Generator(keyFromPath(9, 0))
  const queries = toArray(primalOf(g.normal([20, 6]))) as number[][]
  const rows = toArray(vectors) as number[][]
  const exhaustive = (q: readonly number[], k: number): number[] =>
    rows
      .map((v, l) => ({ l, s: v.reduce((a, x, j) => a + x * (q[j] ?? 0), 0) }))
      .sort((a, b) => b.s - a.s)
      .slice(0, k)
      .map((c) => c.l)

  it('returns the exact top k when the beam covers every leaf, having scored every label', () => {
    const internal = tree.nodes.filter((node) => node.children !== null).length
    for (const q of queries) {
      const found = beamSearch(tree, q, { beam: leaves, k: 5 })
      expect(found.top).toEqual(exhaustive(q, 5))
      expect(found.leaves.length).toBe(leaves)
      // Two children per expanded node and every label.
      expect(found.scored).toBeLessThanOrEqual(2 * internal + L)
      expect(found.scored).toBeGreaterThanOrEqual(L)
    }
  })

  it('finds the nearest label of a query beside a label with a small beam, scoring far fewer than all', () => {
    let hits = 0
    let scored = 0
    const planted = [3, 20, 41, 58, 77, 90, 101, 119, 7, 66]
    for (const l of planted) {
      const q = (rows[l] ?? []).map((x, j) => x + 0.02 * Math.sin(j + l))
      const found = beamSearch(tree, q, { beam: 2, k: 1 })
      if (found.top[0] === exhaustive(q, 1)[0]) hits++
      scored += found.scored
    }
    expect(hits).toBeGreaterThanOrEqual(9)
    // A beam of 2 scores at most 2 * 2 * depth nodes and two leaves.
    expect(scored / planted.length).toBeLessThan(L / 3)
  })

  it('returns fewer than k when the leaves reached hold fewer, and nothing is repeated', () => {
    const found = beamSearch(tree, queries[0] ?? [], { beam: 1, k: 50 })
    expect(found.top.length).toBe(8)
    expect(new Set(found.top).size).toBe(8)
    expect(found.leaves.length).toBe(1)
  })

  it('takes a custom score for nodes and labels, and asks about both', () => {
    const asked = new Set<BeamTarget['kind']>()
    const found = beamSearch(tree, queries[0] ?? [], {
      beam: leaves,
      k: 4,
      score: (target) => {
        asked.add(target.kind)
        return target.kind === 'label' ? -target.label : 0
      },
    })
    expect(found.top).toEqual([0, 1, 2, 3])
    expect([...asked].sort()).toEqual(['label', 'node'])
  })

  it('refuses a bad beam, k, query and a score that is not a number', () => {
    const q = queries[0] ?? []
    expect(() => beamSearch(tree, q, { beam: 0, k: 1 })).toThrow(/beam/)
    expect(() => beamSearch(tree, q, { beam: 1, k: 0 })).toThrow(/k must/)
    expect(() => beamSearch(tree, [1, 2], { beam: 1, k: 1 })).toThrow(/vector of length 6/)
    expect(() => beamSearch(tree, q, { beam: 1, k: 1, score: () => Number.NaN })).toThrow(/not a number/)
  })
})
