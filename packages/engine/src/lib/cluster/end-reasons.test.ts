/**
 * A run that ends by its own rule says why (observability audit C-F03): the rows of the domain's observability table,
 * each with the words its end event now carries. No status word changed.
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-cluster-cases.ts'
import { key } from '../random/index.ts'
import { type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'

const endOf = (id: string): EndEvent => {
  const c = cases.find((x) => x.id === id)
  if (c === undefined) throw new Error(`no case ${id}`)
  const subject = c.subject
  if (subject.type === 'algorithm') {
    const rec = recorder()
    runAlgorithm(subject.make(), { maxSteps: c.steps, seed: 0, tracer: rec })
    return rec.run().events.at(-1) as EndEvent
  }
  if (subject.type !== 'estimator' || subject.make().session === undefined) throw new Error(`${id} has no session`)
  const options = { logs: 'all', mode: 'eager', steps: c.steps, past: false, key: key(0) } as const
  const driven = subject.make().session?.(subject.data, options) as { run(): { readonly events: readonly unknown[] } }
  return driven.run().events.at(-1) as EndEvent
}

const shift = /^the squared shift of the centres was within tolerance \(/
const exchange = 'no exchange of a medoid for another row lowers the cost'

const rows: readonly (readonly [string, 'converged' | 'completed', string | RegExp])[] = [
  ['lloydAlgorithm', 'converged', shift],
  ['pamAlgorithm', 'converged', exchange],
  ['agglomerativeAlgorithm', 'completed', 'every row joined: 11 merges'],
  ['bistochasticNormalizeAlgorithm', 'converged', /^the last scaling changed the matrix by less than the tolerance \(/],
  ['kMeans', 'converged', shift],
  ['elkanKMeans', 'converged', shift],
  ['bisectingKMeans', 'completed', '3 clusters found'],
  ['kernelKMeans', 'converged', 'no point changed cluster'],
  ['copKMeans', 'converged', 'no point changed cluster'],
  ['fuzzyCMeans', 'converged', /^the largest move of a centre was within tolerance \(/],
  ['kMedoids', 'converged', exchange],
  ['dbscan', 'completed', 'all 12 rows visited'],
  ['optics', 'completed', 'all 12 rows ordered'],
  ['hdbscanEstimator', 'completed', 'the last phase labelled all 12 rows'],
  ['meanShift', 'converged', 'none of the 12 seeds is still moving'],
  ['agglomerativeClustering', 'completed', 'every row joined: 11 merges'],
  ['birch', 'completed', 'all 12 rows inserted'],
  ['affinityPropagation', 'converged', 'the exemplars were stable for 5 iterations'],
  ['spectralClustering', 'converged', shift],
  ['spectralBiclustering', 'converged', shift],
]

describe('a clustering run that ends by its own rule says why', () => {
  it.each(rows)('%s', (id, status, reason) => {
    const end = endOf(id)
    expect(end.status).toBe(status)
    if (typeof reason === 'string') expect(end.reason).toBe(reason)
    else expect(end.reason).toMatch(reason)
  })
})
