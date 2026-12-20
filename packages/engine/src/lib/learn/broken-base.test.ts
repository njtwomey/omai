// A wrapper of a base estimator ends `diverged` when a fit of its base does. An inner fit keeps no run status, and a
// network whose training diverged still returns parameters: the wrappers used to end `converged` over them.

import { describe, expect, it } from 'vitest'
import type { Estimator, Fitted, LearnData } from '../estimator/estimator.ts'
import { mlpClassifier, mlpRegressor } from '../networks/mlp.ts'
import { key } from '../random/index.ts'
import { recorder, runAlgorithm } from '../trace/index.ts'
import { oneVsRest } from './multiclass.ts'
import { classifierChain } from './multilabel.ts'
import { rakel } from './multilabel-ensembles.ts'
import { multiOutputRegressor } from './multioutput.ts'
import { coTeaching } from './noisy-labels.ts'
import { coTraining, s3vm, selfTraining, triTraining } from './semi-supervised.ts'
import { deepEnsembleAlgorithm } from './uncertainty.ts'
import { bagData, elkanNoto, multipleInstanceSvm } from './weak-supervision.ts'

const n = 24
// Features of 1e200 overflow the network, whose parameters are then not numbers.
const x = Array.from({ length: n }, (_, i) => [1e200 * (Math.sin(i * 1.3) + (i % 2)), 1e200 * Math.cos(i * 0.7)])
const y = Array.from({ length: n }, (_, i) => i % 2)
const partial = y.map((v, i) => (i < 8 ? v : -1))
const multi = y.map((v, i) => [v, i % 3 === 0 ? 1 : 0, i % 5 === 0 ? 1 : 0])
const network = mlpClassifier({ hidden: [4], optimiser: 'sgd', learningRate: 1, epochs: 5 })

const endOf = (estimator: { fit: Estimator['fit'] }, data: LearnData): unknown => {
  const fitted = estimator.fit(data, { key: key(0) }) as Fitted & {
    run: { events: readonly { type: string; runId: string }[] }
  }
  // The end of the wrapper's own run: its members' runs nest under it, each with an end of its own.
  const root = fitted.run.events.find((e) => e.type === 'run')?.runId
  return fitted.run.events.find((e) => e.type === 'end' && e.runId === root)
}

describe('a base estimator whose fit breaks down', () => {
  const wrappers: Readonly<Record<string, [{ fit: Estimator['fit'] }, LearnData]>> = {
    selfTraining: [selfTraining({ estimator: network }), { x, y: partial }],
    coTraining: [coTraining({ estimator: network }), { x, y: partial }],
    triTraining: [triTraining({ estimator: network }), { x, y: partial }],
    s3vm: [s3vm({ estimator: network }), { x, y: partial }],
    coTeaching: [coTeaching({ estimator: network }), { x, y }],
    elkanNoto: [elkanNoto({ estimator: network }), { x, y }],
    multipleInstanceSvm: [
      multipleInstanceSvm({ estimator: network }),
      bagData(
        x,
        y.map((_, i) => Math.floor(i / 4)),
        { y: y.map((_, i) => Math.floor(i / 4) % 2) },
      ),
    ],
    oneVsRest: [oneVsRest({ estimator: network }), { x, y }],
    classifierChain: [classifierChain({ estimator: network }), { x, y: multi }],
    rakel: [rakel({ estimator: network }), { x, y: multi }],
    multiOutputRegressor: [
      multiOutputRegressor({ estimator: mlpRegressor({ hidden: [4], optimiser: 'sgd', learningRate: 1, epochs: 5 }) }),
      { x, y: multi },
    ],
  }

  const broken = { status: 'diverged', reason: 'a fit of the base estimator gives values that are not numbers' }

  it.each(Object.entries(wrappers))('%s ends diverged and says the base did', (_name, [estimator, data]) => {
    expect(endOf(estimator, data)).toMatchObject(broken)
  })

  it('a deep ensemble of such members ends diverged too', () => {
    const rec = recorder()
    const algorithm = deepEnsembleAlgorithm(network, { x, y }, { members: 2 })
    expect(runAlgorithm(algorithm, { maxSteps: 2, seed: 0, tracer: rec }).status).toBe('diverged')
    // The members' own runs nest in the same tape and end first, so read the end of the ensemble's run.
    const events = rec.run().events
    const root = events[0]?.runId
    expect(events.find((e) => e.type === 'end' && e.runId === root)).toMatchObject(broken)
  })
})
