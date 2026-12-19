/**
 * A run that ends by its own rule says why (observability audit P-F02): the rows of the domain's observability table,
 * and the stop tests no row reaches within its budget, each with the words its end event now carries. No status word
 * changed.
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-decomposition-cases.ts'
import { key } from '../random/index.ts'
import { type Algorithm, type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'
import {
  dictionaryLearningAlgorithm,
  latentDirichletAllocation,
  miniBatchDictionaryLearningAlgorithm,
  miniBatchNmfAlgorithm,
  nmfAlgorithm,
} from './index.ts'

const ran = (algorithm: Algorithm<unknown>, maxSteps: number): EndEvent => {
  const rec = recorder()
  runAlgorithm(algorithm, { maxSteps, seed: 0, tracer: rec })
  return rec.run().events.at(-1) as EndEvent
}

const endOf = (id: string): EndEvent => {
  const c = cases.find((x) => x.id === id)
  if (c === undefined) throw new Error(`no case ${id}`)
  const subject = c.subject
  if (subject.type === 'algorithm') return ran(subject.make(), c.steps)
  if (subject.type !== 'estimator' || subject.make().session === undefined) throw new Error(`${id} has no session`)
  const options = { logs: 'all', mode: 'eager', steps: c.steps, past: false, key: key(0) } as const
  const driven = subject.make().session?.(subject.data, options) as { run(): { readonly events: readonly unknown[] } }
  return driven.run().events.at(-1) as EndEvent
}

const two = '2 components found'

const rows: readonly (readonly [string, 'converged' | 'completed', string | RegExp])[] = [
  ['pcaSvdAlgorithm', 'completed', two],
  ['powerPcaAlgorithm', 'completed', two],
  ['truncatedSvdAlgorithm', 'completed', two],
  ['plsAlgorithm', 'completed', two],
  ['fastIcaDeflationAlgorithm', 'completed', two],
  ['pca', 'completed', two],
  ['incrementalPca', 'completed', '3 batches read'],
  ['sparsePca', 'completed', two],
  ['truncatedSvd', 'completed', two],
  ['probabilisticPca', 'completed', two],
  ['ojaPca', 'completed', 'all 9 batches read, in 3 passes'],
  ['factorAnalysis', 'converged', /^the log likelihood gained less than the tolerance \(/],
  ['robustPca', 'converged', /^the residual and the change of the sparse part are within tolerance \(/],
  ['fastIca', 'converged', /^the unmixing turned by less than the tolerance \(/],
  ['plsRegression', 'completed', two],
  ['plsCanonical', 'completed', two],
  ['cca', 'completed', two],
]

const x = [
  [1, 2, 0],
  [2, 4, 1],
  [0, 1, 3],
  [3, 1, 0],
]
const w0 = [[1], [1], [1], [1]]
const h0 = [[1, 1, 1]]

describe('a decomposition run that ends by its own rule says why', () => {
  it.each(rows)('%s', (id, status, reason) => {
    const end = endOf(id)
    expect(end.status).toBe(status)
    if (typeof reason === 'string') expect(end.reason).toBe(reason)
    else expect(end.reason).toMatch(reason)
  })

  it('NMF, and the two ends of mini-batch NMF', () => {
    expect(ran(nmfAlgorithm(x, w0, h0, { tol: 0.5 }), 100)).toMatchObject({
      status: 'converged',
      reason: 'over 10 updates the error fell by less than 0.5 of its starting value',
    })
    expect(ran(miniBatchNmfAlgorithm(x, w0, h0, { tol: 10 }), 100).reason).toMatch(
      /^the components changed by no more than the tolerance \(/,
    )
    expect(ran(miniBatchNmfAlgorithm(x, w0, h0, { tol: 0, maxNoImprovement: 2 }), 100)).toMatchObject({
      status: 'converged',
      reason: 'the smoothed batch cost has not improved for 2 batches',
    })
    expect(
      ran(miniBatchNmfAlgorithm(x, w0, h0, { tol: 0, maxNoImprovement: null, maxIterations: 3 }), 100),
    ).toMatchObject({
      status: 'completed',
      reason: 'all 3 batches read',
    })
  })

  it('dictionary learning, batch and online', () => {
    const start = [
      [1, 0, 0],
      [0, 1, 0],
    ]
    expect(ran(dictionaryLearningAlgorithm(x, start, { tol: 1 }), 50).reason).toMatch(
      /^the relative fall of the objective was below the tolerance \(/,
    )
    expect(ran(miniBatchDictionaryLearningAlgorithm(x, start, { tol: 10, batchSize: 4 }), 50).reason).toMatch(
      /^the atoms changed by no more than the tolerance \(/,
    )
    // Rows that are the atoms themselves: the dictionary stays where it is, so the smoothed cost cannot improve.
    const atoms = [...start, ...start]
    const still = miniBatchDictionaryLearningAlgorithm(atoms, start, { tol: 0, batchSize: 4, maxNoImprovement: 2 })
    expect(ran(still, 200).reason).toBe('the smoothed batch cost has not improved for 2 batches')
  })

  it('LDA with its perplexity rule on', () => {
    const counts = [
      [5, 4, 0, 1],
      [0, 1, 5, 4],
      [4, 5, 1, 0],
      [1, 0, 4, 5],
    ]
    const est = latentDirichletAllocation({ nComponents: 2, maxIterations: 40, evaluateEvery: 1, perpTol: 10 })
    const events = est.fit({ x: counts }, { logs: 'all', key: key(0) }).run.events
    expect(events.at(-1)).toMatchObject({
      status: 'converged',
      reason: 'the perplexity moved by less than 10 between two evaluations',
    })
  })
})
