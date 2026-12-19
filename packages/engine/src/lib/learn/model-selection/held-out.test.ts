// validateOnHeldOut: each fold's held-out rows are given to the model as validation rows to watch, never to act on.
import { describe, expect, it } from 'vitest'
import { isOmaiError } from '../../base/index.ts'
import { crossEntropy } from '../../losses/index.ts'
import { mlpClassifier } from '../../networks/index.ts'
import { mlp } from '../../nn/module/containers.ts'
import { observableTrainer, TRAINER_FIT } from '../../nn/trainer/observable-trainer.ts'
import { earlyStopping } from '../../nn/training/callbacks.ts'
import { adam } from '../../optim/index.ts'
import { key } from '../../random/index.ts'
import { metricSeries, recorder, type TraceEvent } from '../../trace/index.ts'
import { decisionTreeClassifier } from '../../trees/index.ts'
import { crossValidate } from './cross-validation.ts'
import { gridSearchCV } from './search.ts'

const data = {
  x: [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [0.1, 0.2],
    [0.9, 0.8],
    [0.2, 0.9],
    [0.8, 0.1],
    [0.5, 0.5],
    [0.3, 0.3],
    [0.7, 0.7],
    [0.4, 0.6],
  ],
  y: [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
}
const net = mlpClassifier({ hidden: [4], epochs: 3, batchSize: 6 }).withObservables({ fit: { 'eval/loss': true } })

/** A tiny trainer whose settings carry the given callbacks. */
const withCallbacks = (callbacks: ReturnType<typeof earlyStopping>[]) =>
  observableTrainer({
    name: 'tiny',
    kind: 'classifier',
    defaults: {},
    channels: { fit: TRAINER_FIT, predict: {} },
    model: (_d, _h, k) => mlp([2, 3, 2], { key: k }),
    objective: () => (p, t) => crossEntropy(p, t),
    optimiser: (lr) => adam({ learningRate: lr }),
    settings: () => ({ learningRate: 0.05, epochs: 3, batchSize: 6, unit: 'epoch', callbacks }),
    query: () => () => ({}),
  }).withObservables({ fit: { 'eval/loss': true } })

/** The `eval/loss` values of each member run of the given name, in the order the runs began. */
function evalLoss(events: readonly TraceEvent[], name = 'mlp-classifier'): number[] {
  const ids = events.flatMap((e) => (e.type === 'run' && e.name === name ? [e.runId] : []))
  return ids.map((id) => events.filter((e) => e.type === 'metric' && e.runId === id && e.name === 'eval/loss').length)
}

describe('validateOnHeldOut', () => {
  it('gives a trainer the rows to watch in place of its own validation data', () => {
    const tiny = withCallbacks([])
    const fitted = tiny.fit(data, { key: key(0), validation: { x: data.x.slice(0, 4), y: data.y.slice(0, 4) } })
    // One value at each epoch's end, as with validation data of its own.
    expect(metricSeries(fitted.run, 'eval/loss').values).toHaveLength(3)
    expect(metricSeries(tiny.fit(data, { key: key(0) }).run, 'eval/loss').values).toHaveLength(0)
  })

  it('records the curve on each fold of crossValidate and each candidate of gridSearchCV', () => {
    const rec = recorder()
    crossValidate(net, data, { cv: 3, key: key(0), tracer: rec, validateOnHeldOut: true })
    // Switched on, the curve is taken at every step (two minibatches an epoch here).
    expect(evalLoss(rec.events)).toEqual([6, 6, 6])
    const none = recorder()
    crossValidate(net, data, { cv: 3, key: key(0), tracer: none })
    expect(evalLoss(none.events)).toEqual([0, 0, 0])
    const search = recorder()
    gridSearchCV(net, { learningRate: [0.01, 0.1] }, data, {
      cv: 2,
      key: key(0),
      tracer: search,
      refit: false,
      validateOnHeldOut: true,
    })
    // Two folds: six training rows, one minibatch an epoch.
    expect(evalLoss(search.events)).toEqual([3, 3, 3, 3])
  })

  it('refuses a callback that would act on the held-out rows, and keeps one on the training loss', () => {
    const stopping = withCallbacks([earlyStopping({ patience: 1 })])
    let caught: unknown
    try {
      crossValidate(stopping, data, { cv: 2, key: key(0), validateOnHeldOut: true, errorScore: 0 })
    } catch (e) {
      caught = e
    }
    expect(isOmaiError(caught, 'value')).toBe(true)
    expect(String(caught)).toMatch(/earlyStopping would act on them/)
    // Early stopping on a split of the training rows, without the option, is as before.
    expect(crossValidate(stopping, data, { cv: 2, key: key(0) }).testScores['score']).toHaveLength(2)
    const onLoss = withCallbacks([earlyStopping({ patience: 1, monitor: 'loss' })])
    expect(
      crossValidate(onLoss, data, { cv: 2, key: key(0), validateOnHeldOut: true }).testScores['score'],
    ).toHaveLength(2)
  })

  it('refuses a model that watches no validation rows', () => {
    expect(() => crossValidate(decisionTreeClassifier(), data, { cv: 2, validateOnHeldOut: true })).toThrow(
      /watches no validation rows/,
    )
  })
})
