/**
 * A state that leaves the finite numbers ends the run `diverged` (observability audit P-F01, P-B3): the decompositions
 * whose `done` was a count or a stop test ended `completed` or `converged` with NaN on the tape. The failure fixtures
 * are the rows of the observability table of the domain (a design of zeros, or scaled by 1e200).
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-decomposition-cases.ts'
import { type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'
import {
  incrementalPca,
  latentDirichletAllocation,
  ldaAlgorithm,
  powerPcaAlgorithm,
  sparsePca,
  sparsePcaAlgorithm,
} from './index.ts'

// The row and the step at which its run now ends.
const rows = [
  ['pcaSvdAlgorithm', 1],
  ['powerPcaAlgorithm', 2],
  ['truncatedSvdAlgorithm', 1],
  ['miniBatchNmfAlgorithm', 1],
  ['pca', 1],
  ['truncatedSvd', 1],
  ['factorAnalysis', 1],
  ['nmf', 0],
  ['miniBatchNmf', 1],
] as const

const ended = (f: { readonly run: { readonly events: readonly unknown[] } }) => (f.run.events.at(-1) as EndEvent).status

const constant = Array.from({ length: 8 }, () => [3, 3, 3])

describe('a decomposition whose state leaves the finite numbers ends diverged', () => {
  it.each(rows)('%s ends at step %i', (id, at) => {
    const c = cases.find((x) => x.id === id)
    const made = c?.failure?.make()
    if (c === undefined || made === undefined) throw new Error(`${id} has no failure fixture`)
    const rec = recorder()
    expect(runAlgorithm(made, { maxSteps: c.steps, seed: 0, tracer: rec })).toMatchObject({
      status: 'diverged',
      steps: at,
    })
    expect(rec.run().events.at(-1) as EndEvent).toMatchObject({
      type: 'end',
      status: 'diverged',
      reason: 'objective or state not finite',
    })
  })

  it('incremental and sparse PCA of a constant design, whose explained shares are 0 over 0', () => {
    const incremental = incrementalPca.with({ nComponents: 1, batchSize: 4 }).fit({ x: constant }, { logs: 'all' })
    expect(ended(incremental)).toBe('diverged')
    expect(ended(sparsePca.with({ nComponents: 1 }).fit({ x: constant }, { logs: 'all' }))).toBe('diverged')
  })

  it('power and sparse PCA of a constant design find every component asked for before they end diverged', () => {
    const x = Array.from({ length: 4 }, () => [1, 2, 3])
    // The components release 0.1.17 returned, from the same seed.
    const released = [
      [
        powerPcaAlgorithm(x, 2),
        [
          [0.954229, 0.143017, 0.262664],
          [0.0510421, 0.787491, -0.61421],
        ],
      ],
      [
        sparsePcaAlgorithm(x, 2),
        [
          [0.954229, 0.143017, 0.262664],
          [0.176718, 0.799485, -0.574104],
        ],
      ],
    ] as const
    for (const [alg, components] of released) {
      const r = runAlgorithm(alg, { maxSteps: 10, seed: 0 })
      expect([r.status, r.steps, r.state.components.length]).toEqual(['diverged', 2, 2])
      for (const [c, row] of components.entries())
        for (const [j, v] of row.entries()) expect(r.state.components[c]?.[j]).toBeCloseTo(v, 5)
    }
  })

  it('incremental PCA whose first batch alone is constant ends completed, as before', () => {
    const x = [...constant.slice(0, 4), [1, 2, 3], [4, 0, 1], [2, 2, 5], [0, 1, 0]]
    const f = incrementalPca.with({ nComponents: 1, batchSize: 4 }).fit({ x }, { logs: 'all' })
    expect(ended(f)).toBe('completed')
    expect(f.params.explainedVarianceRatio.every(Number.isFinite)).toBe(true)
  })

  it('LDA on a corpus with no words, which has no perplexity; one empty document is ordinary', () => {
    const start = [
      [1, 2, 3],
      [3, 2, 1],
    ]
    const none = ldaAlgorithm(
      [
        [0, 0, 0],
        [0, 0, 0],
      ],
      start,
    )
    expect(runAlgorithm(none, { maxSteps: 3, seed: 0 })).toMatchObject({ status: 'diverged', steps: 1 })
    const some = ldaAlgorithm(
      [
        [0, 0, 0],
        [4, 0, 1],
      ],
      start,
    )
    expect(runAlgorithm(some, { maxSteps: 3, seed: 0 }).status).toBe('completed')
    const x = [
      [0, 0],
      [0, 0],
    ]
    expect(ended(latentDirichletAllocation.with({ nComponents: 2 }).fit({ x }, { logs: 'all' }))).toBe('diverged')
  })
})
