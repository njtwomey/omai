import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { contextualSbm } from '../datasets/index.ts'
import { adjustedRandScore } from '../metrics/index.ts'
import { key } from '../random/index.ts'
import { defaults } from '../space/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { labelPropagation, labelPropagationKnobs, leiden, leidenAlgorithm, louvain } from './community.ts'
import { graph } from './graph.ts'

/** A block model of 150 nodes in three planted communities, and the planted labels. */
function blockModel(seed: number, lambda: number, degree: number) {
  const knobs = { nodes: 150, blocks: 3, lambda, degree, features: 0 }
  const record = generate(contextualSbm, { knobs, key: key(seed) }).data.graphs[0]
  if (record === undefined) throw new Error('the block model gave no graph')
  if (record.nodeLabels === undefined) throw new Error('the block model gave no labels')
  const edges = toArray(record.edges) as [number, number][]
  return { g: graph(edges, { nodes: 150 }), planted: Array.from(toFlat(record.nodeLabels)) }
}

const ari = (planted: readonly number[], labels: ArrayLike<number>): number =>
  adjustedRandScore(planted, Array.from(labels)).estimate.value

// The review of December 2026 read 53 and 54 communities (adjusted Rand index 0.07) off a Leiden run on these graphs:
// the state's labels and the communities channel were those of the refined parts, and the refinement drew its merges
// with the gains divided by the total weight, so theta acted 900 times larger than in igraph and NetworkX.
describe('leidenAlgorithm on a clear block model', () => {
  it.each([5, 6])('finds the three planted communities, as Louvain does (key %i)', (seed) => {
    const { g, planted } = blockModel(seed, 10, 12)
    const algorithm = leidenAlgorithm(g)
    const { state } = runAlgorithm(algorithm, { seed: 0, maxSteps: 400 })
    expect(new Set(state.labels).size).toBe(3)
    expect(ari(planted, state.labels)).toBe(1)
    expect(algorithm.observe?.(state, 0).metrics?.['communities']).toBe(3)
    expect(leiden(g, { seed: 0 }).count).toBe(3)
    expect(louvain(g, { seed: 0 }).count).toBe(3)
  })

  it('keeps aggregating until the communities stop contracting, so it does no worse than Louvain on a weak one', () => {
    const { g, planted } = blockModel(5, 6, 15)
    const { state } = runAlgorithm(leidenAlgorithm(g), { seed: 0, maxSteps: 400 })
    const found = louvain(g, { seed: 0 })
    const louvainLabels = new Int32Array(150)
    found.components.forEach((c, i) => {
      for (const v of c) louvainLabels[v] = i
    })
    expect(new Set(state.labels).size).toBe(3)
    expect(state.level.n).toBe(3)
    expect(ari(planted, state.labels)).toBeGreaterThanOrEqual(ari(planted, louvainLabels))
  })
})

describe('labelPropagationKnobs', () => {
  it('runs label propagation on its defaults as on no options', () => {
    const { g } = blockModel(5, 8, 10)
    const options = defaults(labelPropagationKnobs) as { weighted: boolean; maxIterations: number }
    expect(options).toEqual({ weighted: false, maxIterations: 100 })
    expect(labelPropagation(g, { ...options, seed: 2 }).labels).toEqual(labelPropagation(g, { seed: 2 }).labels)
  })
})
