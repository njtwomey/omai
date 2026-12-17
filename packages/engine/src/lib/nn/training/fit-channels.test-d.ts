/**
 * The names a training run declares come from its options: validation metrics and callbacks.
 */

import { describe, expectTypeOf, it } from 'vitest'
import type { TabularData } from '../../data/index.ts'
import { type Algorithm, observedRun, type RealSteps } from '../../trace/index.ts'
import type { Module } from '../module/module.ts'
import {
  type Callback,
  earlyStopping,
  gradNormLogger,
  learningRateMonitor,
  type NormSteps,
  paramNormLogger,
} from './callbacks.ts'
import { type FitOptions, type FitPath, fitAlgorithm, fitChannels } from './fit.ts'
import type { TrainState } from './state.ts'

describe('a training run', () => {
  const model = {} as Module
  const data = {} as TabularData
  const base = {} as { loss: NonNullable<FitOptions['loss']>; epochs: number }
  const run = { maxSteps: 1 }

  it('names its validation metrics and what its callbacks write', () => {
    const options = {
      ...base,
      validation: { data, metrics: { bias: () => 0 } },
      callbacks: [gradNormLogger(), paramNormLogger(), learningRateMonitor(0.1), earlyStopping()],
    }
    const algorithm = fitAlgorithm(model, data, options)
    const out = observedRun(algorithm, fitChannels(options), 'all', run)
    expectTypeOf(out.observed.val_bias).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed.loss).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed.lr).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed.gradNorm).toEqualTypeOf<RealSteps>()
    expectTypeOf(out.observed['gradNorm/*']).toEqualTypeOf<NormSteps>()
    // Only the callback names this one.
    expectTypeOf(out.observed['paramNorm/total']).toEqualTypeOf<RealSteps>()
    // @ts-expect-error no such metric
    out.observed.val_accuracy
    // @ts-expect-error its logger is not among the callbacks
    out.observed['grad/*']
  })

  it('has only the run’s own channels without them', () => {
    const options = { ...base }
    const algorithm = fitAlgorithm(model, data, options)
    expectTypeOf(algorithm).toEqualTypeOf<Algorithm<TrainState, FitPath>>()
    const table = fitChannels(options)
    // @ts-expect-error no validation
    observedRun(algorithm, table, { val_bias: true }, run)
  })

  it('cannot name what the type of the options does not', () => {
    const options = {} as FitOptions
    expectTypeOf(fitAlgorithm(model, data, options)).toEqualTypeOf<Algorithm<TrainState, FitPath>>()
    const mine: Callback = { name: 'mine' }
    expectTypeOf(fitAlgorithm(model, data, { ...base, callbacks: [mine] })).toEqualTypeOf<
      Algorithm<TrainState, FitPath>
    >()
  })

  it('still refuses an option it does not have', () => {
    // @ts-expect-error a misspelt option
    fitAlgorithm(model, data, { ...base, optimiser: undefined })
  })
})
