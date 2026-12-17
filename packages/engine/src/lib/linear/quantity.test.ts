import { describe, expect, it } from 'vitest'
import {
  channels,
  contractSchema,
  type MetricQuantity,
  metricsOfQuantity,
  recorder,
  type TraceSchema,
} from '../trace/index.ts'
import { ardAlgorithm } from './ard.ts'
import { bayesianLinearAlgorithm, evidenceContract, maximiseEvidenceAlgorithm } from './bayesian.ts'
import { bayesianOnlineContract } from './bayesian-online.ts'
import { designOf } from './design.ts'
import { groupLassoAlgorithm } from './group-lasso.ts'
import { linearModel } from './model.ts'

const t = Array.from({ length: 24 }, (_, i) => i / 8)
const x = t.map((v) => [1, v])
const y = t.map((v, i) => 1 + 2 * v + 0.1 * Math.sin(7 * i))
const design = designOf({ x, y }, 'quantity test')

/** The names an algorithm's declared schema gives a quantity. */
const declared = (algorithm: { readonly schema?: TraceSchema }, quantity: MetricQuantity): string[] =>
  metricsOfQuantity(algorithm.schema ?? channels({}), quantity)

describe('the quantities the linear estimators declare', () => {
  it('the evidence of the Bayesian models is tagged, in the schema and in the contract', () => {
    // The run records the number twice, as the metric of a step and on the contract's path, and declares both.
    expect(declared(maximiseEvidenceAlgorithm(design, { alpha: 1, beta: 1 }), 'evidence')).toEqual([
      'logEvidence',
      'evidence/logEvidence',
    ])
    expect(metricsOfQuantity(contractSchema(evidenceContract), 'evidence')).toEqual(['evidence/logEvidence'])
    expect(metricsOfQuantity(contractSchema(bayesianOnlineContract), 'evidence')).toEqual(['blr/log-evidence'])
    const batch = bayesianLinearAlgorithm(design, { alpha: 1, beta: 25 }, [0, 1, 2])
    expect(declared(batch, 'evidence')).toEqual(['logEvidence'])
  })

  it('ARD has a change and an evidence; the evidence is not its objective', () => {
    const ard = ardAlgorithm(design)
    expect(declared(ard, 'change')).toEqual(['change'])
    expect(declared(ard, 'evidence')).toEqual(['logEvidence'])
    expect(declared(ard, 'objective')).toEqual([])
  })

  it('a penalised model has its objective and its optimality measure', () => {
    const lasso = groupLassoAlgorithm(design)
    expect(declared(lasso, 'objective')).toEqual(['objective'])
    expect(declared(lasso, 'stationarity')).toEqual(['kkt'])
  })

  it('the estimator asks for its objective by quantity whichever solver it was given', () => {
    const data = { x: t.map((v, i) => [Math.sin(i), v]), y: t.map((_, i) => (Math.sin(3 * i) > 0 ? 1 : 0)) }
    const names = (solver: 'irls' | { kind: 'lbfgs' }): Record<string, string[]> => {
      const rec = recorder()
      linearModel({ family: 'binomial', alpha: 0.01, l1Ratio: 0, solver }).fit(data, { tracer: rec })
      const run = rec.run()
      return Object.fromEntries(
        (['objective', 'stationarity', 'change', 'evaluations'] as const).map((q) => [q, metricsOfQuantity(run, q)]),
      )
    }
    // the same fit logs `loss` under L-BFGS and `objective` under IRLS
    expect(names({ kind: 'lbfgs' })).toMatchObject({
      objective: ['loss'],
      stationarity: ['gradNorm'],
      evaluations: ['nfev'],
    })
    expect(names('irls')).toMatchObject({ objective: ['objective'], change: ['change'] })
  })
})
