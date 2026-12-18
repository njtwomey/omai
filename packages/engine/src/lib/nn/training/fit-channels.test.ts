import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { sgd } from '../../optim/index.ts'
import { key } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { observedRun, policies, recorder, runAlgorithm } from '../../trace/index.ts'
import { mlp } from '../index.ts'
import {
  activationLogger,
  gradNormLogger,
  learningRateMonitor,
  paramNormLogger,
  reduceLROnPlateau,
  updateLogger,
  valueLogger,
} from './callbacks.ts'
import { fitAlgorithm, fitChannels } from './fit.ts'

const data = xy([[0], [1], [2], [3]], [[1], [3], [5], [7]])
const model = () => mlp([1, 3, 1], { key: key(0) })
const options = () => ({
  loss: mse,
  optimizer: sgd({ learningRate: 0.05 }),
  epochs: 2,
  batchSize: 2,
  validation: { data, metrics: { bias: () => 0.5 } },
  callbacks: [
    gradNormLogger(),
    paramNormLogger(),
    updateLogger(),
    valueLogger(),
    learningRateMonitor(0.05),
    reduceLROnPlateau(),
    activationLogger({ norms: true }),
  ],
})

describe('fitChannels', () => {
  it('reads what a run of fitAlgorithm writes, its parameters and callbacks by name', () => {
    const o = options()
    const run = observedRun(fitAlgorithm(model(), data, o), fitChannels(o), 'all', { maxSteps: 4 })
    const { observed } = run
    expect(toFlat(observed.loss.values).length).toBeGreaterThan(0)
    expect(toFlat(observed.val_bias.values)).toEqual([0.5, 0.5])
    expect(Object.keys(observed['params.*'].values[0] ?? {}).length).toBeGreaterThan(1)
    expect(Object.keys(observed['grads.*'].values[0] ?? {})).toEqual(Object.keys(observed['params.*'].values[0] ?? {}))
    expect(Object.keys(observed['gradNorm/*'].values[0] ?? {}).length).toBeGreaterThan(1)
    expect(Object.keys(observed['paramNorm/*'].values[0] ?? {}).length).toBeGreaterThan(1)
    // The global gradient norm is the run's own `gradNorm`; the parameter logger writes its total beside the parameters.
    expect(toFlat(observed.gradNorm.values).length).toBe(4)
    expect(Object.keys(observed['gradNorm/*'].values[0] ?? {})).not.toContain('total')
    expect(Object.keys(observed['paramNorm/*'].values[0] ?? {})).toContain('total')
    expect(Object.keys(observed['updateRatio/*'].values[0] ?? {}).length).toBeGreaterThan(0)
    expect(Object.keys(observed['grad/*'].values[0] ?? {}).length).toBeGreaterThan(1)
    expect(Object.keys(observed['activation/*'].values[0] ?? {}).length).toBeGreaterThan(0)
    expect(Object.keys(observed['activations.*'].values[0] ?? {}).length).toBeGreaterThan(0)
    expect(toFlat(observed.lr.values).length).toBe(4)
    expect(toFlat(observed.phase.values).length).toBe(0)
  })

  it('leaves the numbers and the tape of the run as they are without it', () => {
    const o = options()
    const plain = recorder()
    const bare = runAlgorithm(fitAlgorithm(model(), data, o), { maxSteps: 4, tracer: plain, policy: policies.debug })
    const p = options()
    const chosen = observedRun(fitAlgorithm(model(), data, p), fitChannels(p), { loss: true }, { maxSteps: 4 })
    expect(chosen.state.loss).toBe(bare.state.loss)
    expect(toFlat(chosen.observed.loss.values).at(-1)).toBe(bare.state.loss)
  })

  it('has no val_ or callback channel without them', () => {
    const o = { loss: mse, optimizer: sgd({ learningRate: 0.05 }), epochs: 1 }
    expect(Object.keys(fitChannels(o))).not.toContain('val_bias')
    expect(Object.keys(fitChannels(o))).not.toContain('updateRatio/*')
  })
})
