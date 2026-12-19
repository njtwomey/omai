/** A trainer's fit records at the sites asked for by name, with no edit to any layer. */

import { describe, expect, it } from 'vitest'
import { crossEntropy } from '../../losses/index.ts'
import { mlpClassifier } from '../../networks/mlp.ts'
import { sequenceModelTrainer } from '../../networks/sequence-model.ts'
import { adam } from '../../optim/index.ts'
import { key, normal } from '../../random/index.ts'
import { full, type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../../trace/index.ts'
import { mlp } from '../module/containers.ts'
import type { Module } from '../module/module.ts'
import { observableTrainer, type SiteRequest, TRAINER_FIT } from './observable-trainer.ts'

const x = toArray(normal(key(1), [40, 3])) as number[][]
const y = x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0))
const data = { x, y }
const rows = Array.from({ length: 12 }, (_, i) => Array.from({ length: 6 }, (_, j) => 1 + ((i + j) % 4)))
const tokens = { x: rows, y: rows }

const net = mlpClassifier({ hidden: [5, 4], epochs: 3, batchSize: 20 })
const sites = { '*.weight': ['gradNorm', 'updateRatio'], '*.relu': ['zeros'] } as const

/** The names a series recorded, over all its steps. */
const names = (series: { readonly values: readonly Readonly<Record<string, number>>[] }): string[] => [
  ...new Set(series.values.flatMap((at) => Object.keys(at))),
]

const predict: ChannelTable<{ readonly 'query/logits': Tensor }> = {
  'query/logits': onceChannel('the output of the network', valueTypes.float64(['queries', 'classes'])),
}

/** A network whose first ReLU never fires: the biases before it are far below zero. */
const dead = observableTrainer({
  name: 'dead-relu',
  kind: 'classifier',
  defaults: {},
  channels: { fit: TRAINER_FIT, predict },
  model: (_d, _h, k): Module => {
    const model = mlp([3, 4, 4, 2], { key: k })
    const { params } = model
    const first = params['0'] as Readonly<Record<string, unknown>>
    model.params = { ...params, '0': { ...first, bias: full([4], -100) } }
    return model
  },
  objective: () => (p, t) => crossEntropy(p, t),
  optimiser: (lr) => adam({ learningRate: lr }),
  settings: () => ({ learningRate: 0.05, epochs: 2, batchSize: 20 }),
  query: () => (_x, _step, forward) => ({ 'query/logits': forward }),
})

/** The same small network for 3 epochs of 4 minibatches, a session step being a minibatch or an epoch. */
const epochs = (unit: 'step' | 'epoch') =>
  observableTrainer({
    name: 'by-epoch',
    kind: 'classifier',
    defaults: {},
    channels: { fit: TRAINER_FIT, predict },
    model: (_d, _h, k): Module => mlp([3, 4, 2], { key: k }),
    objective: () => (p, t) => crossEntropy(p, t),
    optimiser: (lr) => adam({ learningRate: lr }),
    settings: () => ({ learningRate: 0.05, epochs: 3, batchSize: 10, unit }),
    query: () => (_x, _step, forward) => ({ 'query/logits': forward }),
  })

describe('a fit that records at sites', () => {
  it('has the channel of each measure asked for, at the sites its patterns match, step by step', () => {
    const fitted = net.fit(data, { key: key(2), sites })
    const { observed } = fitted
    expect(Object.keys(observed)).toEqual(['gradNorm/*', 'updateRatio/*', 'activation_zeros/*'])
    expect(names(observed['gradNorm/*'])).toEqual(['0.weight', '2.weight', '4.weight'])
    expect(names(observed['updateRatio/*'])).toEqual(['0.weight', '2.weight', '4.weight'])
    expect(names(observed['activation_zeros/*'])).toEqual(['1.relu', '3.relu'])
    for (const series of Object.values(observed)) expect(toFlat(series.steps)).toEqual([0, 1, 2, 3, 4, 5])
    // @ts-expect-error a measure that was not asked for is not there
    expect(observed['updateNorm/*']).toBeUndefined()
  })

  it('shows a dead ReLU layer as all zeros, and no gradient to what feeds it', () => {
    const { observed } = dead.fit(data, { key: key(2), sites: { '*.relu': ['zeros'], '*.weight': ['gradNorm'] } })
    const zeros = observed['activation_zeros/*'].values
    expect(zeros.map((at) => at['1.relu'])).toEqual(zeros.map(() => 1))
    expect(zeros.every((at) => (at['3.relu'] as number) < 1)).toBe(true)
    const norms = observed['gradNorm/*'].values
    expect(norms.map((at) => at['0.weight'])).toEqual(norms.map(() => 0))
    expect(norms.some((at) => (at['4.weight'] as number) > 0)).toBe(true)
  })

  it('works on a sequence model, down its whole tree', () => {
    const model = sequenceModelTrainer({ dim: 6, layers: 2, ffn: 'gated', steps: 3, batchSize: 4 })
    const { observed } = model.fit(tokens, {
      key: key(3),
      sites: { '**.weight': ['gradNorm', 'updateNorm'], '**': ['zeros'] },
    })
    const weights = names(observed['gradNorm/*'])
    expect(weights.every((n) => n.endsWith('.weight') || n === 'weight')).toBe(true)
    expect(weights.filter((n) => n.startsWith('layers.1.')).length).toBeGreaterThan(2)
    expect(names(observed['updateNorm/*'])).toEqual(weights)
    const outputs = names(observed['activation_zeros/*'])
    expect(outputs.filter((n) => n.startsWith('layers.0.')).length).toBeGreaterThan(2)
  })

  it('trains as a fit that records nothing does', () => {
    const plain = net.fit(data, { key: key(2) })
    const watched = net.fit(data, { key: key(2), sites })
    expect(watched.params).toEqual(plain.params)
    expect(Object.keys(plain.observed)).toEqual([])
    expect(plain.run.events.some((e) => 'name' in e && String(e.name).startsWith('gradNorm/'))).toBe(false)
  })

  it('adds to what withObservables switched on, which keeps every site', () => {
    const { observed } = net
      .withObservables({ fit: { 'gradNorm/*': true } })
      .fit(data, { key: key(2), sites: { '0.weight': ['gradNorm', 'updateRatio'] } })
    expect(names(observed['gradNorm/*'])).toEqual(['0.bias', '0.weight', '2.bias', '2.weight', '4.bias', '4.weight'])
    expect(names(observed['updateRatio/*'])).toEqual(['0.weight'])
  })

  it('takes a request typed only as one, whose channels may then be absent', () => {
    const asked: SiteRequest = { '4.*': ['updateNorm'] }
    const { observed } = net.fit(data, { key: key(2), sites: asked })
    expect(names(observed['updateNorm/*'] ?? { values: [] })).toEqual(['4.bias', '4.weight'])
    expect(observed['gradNorm/*']).toBeUndefined()
  })

  it('has one value per site at a step of an epoch, the mean over its minibatches', () => {
    const asked = { '*.weight': ['gradNorm', 'updateRatio'], '*.relu': ['zeros'] } as const
    const byEpoch = epochs('epoch').fit(data, { key: key(2), sites: asked })
    const byStep = epochs('step').fit(data, { key: key(2), sites: asked })
    for (const family of ['gradNorm/*', 'updateRatio/*', 'activation_zeros/*'] as const) {
      expect(toFlat(byEpoch.observed[family].steps)).toEqual([0, 1, 2])
      expect(toFlat(byStep.observed[family].steps)).toHaveLength(12)
      const logged = byEpoch.run.events.filter((e) => e.type === 'metric' && e.name.startsWith(family.slice(0, -1)))
      expect(logged).toHaveLength(3 * Object.keys(byEpoch.observed[family].values[0] as object).length)
      // The first epoch: its minibatch order is drawn from the first step's key in both runs (a later epoch's comes from
      // the key of the step that begins it, which is another step in a run by minibatch).
      for (const [site, value] of Object.entries(byEpoch.observed[family].values[0] as Record<string, number>)) {
        const minibatches = byStep.observed[family].values.slice(0, 4).map((at) => (at as Record<string, number>)[site])
        expect(value).toBeCloseTo((minibatches as number[]).reduce((a, b) => a + b, 0) / 4, 12)
      }
    }
  })

  it('refuses a pattern that matches no site of its measure, and lists them', () => {
    expect(() => net.fit(data, { sites: { '*.relu': ['gradNorm'] } })).toThrow(
      /no site for 'gradNorm' matches '\*\.relu' \(its sites are 0\.bias, 0\.weight/,
    )
    expect(() => net.fit(data, { sites: { '*.tanh': ['zeros'] } })).toThrow(/its sites are .*1\.relu/)
    expect(() => net.fit(data, { sites: { '*': ['deadness' as 'zeros'] } })).toThrow(/no site measure 'deadness'/)
  })
})
