import { describe, expect, it } from 'vitest'
import { CommunityLinks, levelGraph } from './_levels.ts'
import { graph } from './index.ts'

describe('CommunityLinks', () => {
  const level = levelGraph(
    graph([
      [0, 1, 2],
      [0, 2, 3],
      [0, 3, 5],
      [0, 4, 7],
    ]),
    true,
  )

  it('sums the weights from a node to each community, listing communities in the order first met', () => {
    const links = new CommunityLinks(level.n)
    // Nodes 1 and 3 are in community 2, node 2 in community 0 and node 4 in community 1.
    links.collect(level, Int32Array.from([9, 2, 0, 2, 1]), 0)
    expect(links.communities).toEqual([2, 0, 1])
    expect([links.weight[2], links.weight[0], links.weight[1]]).toEqual([2 + 5, 3, 7])
    expect(links.weight[3]).toBe(0)
  })

  it('forgets a node on clear, so the next node starts from nothing', () => {
    const links = new CommunityLinks(level.n)
    links.collect(level, Int32Array.from([9, 2, 0, 2, 1]), 0)
    links.clear()
    expect(links.communities).toEqual([])
    expect(Array.from(links.weight)).toEqual([0, 0, 0, 0, 0])
    links.collect(level, Int32Array.from([0, 0, 0, 0, 0]), 0)
    expect(links.communities).toEqual([0])
    expect(links.weight[0]).toBe(2 + 3 + 5 + 7)
  })

  it('counts a community met only through zero weights, as a map keyed by community would', () => {
    const zero = levelGraph(
      graph([
        [0, 1, 0],
        [0, 2, 1],
      ]),
      true,
    )
    const links = new CommunityLinks(zero.n)
    links.collect(zero, Int32Array.from([5, 1, 2]), 0)
    expect(links.communities).toEqual([1, 2])
    expect(links.weight[1]).toBe(0)
  })

  it('grows for labels beyond its size (the fresh labels of Leiden)', () => {
    const links = new CommunityLinks(level.n)
    links.collect(level, Int32Array.from([0, 40, 41, 40, 1000]), 0)
    expect(links.communities).toEqual([40, 41, 1000])
    expect([links.weight[40], links.weight[41], links.weight[1000]]).toEqual([2 + 5, 3, 7])
    links.clear()
    expect(links.weight[40]).toBe(0)
  })
})
