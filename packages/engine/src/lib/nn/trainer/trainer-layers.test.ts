/** A trainer's layers are those of its whole module tree, and what the training loop knows of them can be asked for. */

import { describe, expect, it } from 'vitest'
import { kanClassifier } from '../../learn/kan.ts'
import { mlpClassifier, mlpRegressor } from '../../learn/mlp.ts'
import { sequenceModelTrainer } from '../../learn/sequence-model.ts'
import { key, normal } from '../../random/index.ts'
import { toArray, toFlat } from '../../tensor/index.ts'
import { Log, tensorSeries } from '../../trace/index.ts'
import { ReLU } from '../module/activations.ts'
import { mlp, Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { layersOf } from './_trainer.ts'

const x = toArray(normal(key(1), [40, 3])) as number[][]
const y = x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0))
const data = { x, y }
const rows = Array.from({ length: 12 }, (_, i) => Array.from({ length: 6 }, (_, j) => 1 + ((i + j) % 4)))
const tokens = { x: rows, y: rows }

const net = mlpClassifier({ hidden: [5, 4], epochs: 3, batchSize: 20 })
const sequences = sequenceModelTrainer({ dim: 6, layers: 1, ffn: 'gated', steps: 4, batchSize: 4 })

/** The layer paths of a model's session. */
const layerPaths = (contract: object): string[] => Object.keys(contract).filter((p) => p.startsWith('layer/'))

describe('the layers of a trainer', () => {
  it('are the modules of the whole tree: a sequence model has many', () => {
    const session = sequences.session(tokens, { key: key(3) })
    const paths = layerPaths(session.contract)
    expect(paths.filter((p) => p.endsWith('/weights')).length).toBeGreaterThan(5)
    const described = Object.entries(session.contract).map(
      ([, source]) => (source as { description?: string }).description,
    )
    expect(described).toContain('the layer layers.0.ffn_norm’s weight (summarised unless asked in full)')
  })

  it('give their outputs where they have them, branches and joins included', () => {
    const paths = layerPaths(sequences.session(tokens, { key: key(3) }).contract).filter((p) =>
      p.endsWith('/activations'),
    )
    const fitted = sequences.fit(tokens, {
      key: key(3),
      logs: Object.fromEntries(paths.map((p) => [p, Log({ every: 2 })])),
    })
    for (const path of paths) expect(tensorSeries(fitted.run, path).length).toBeGreaterThan(0)
  })

  it('keep their numbers in a flat network', () => {
    const paths = layerPaths(mlpRegressor({ hidden: [5], epochs: 1 }).session(data, { key: key(0) }).contract)
    expect(paths).toEqual([
      'layer/0/activations',
      'layer/0/weights',
      'layer/0/params',
      'layer/1/activations',
      'layer/2/activations',
      'layer/2/weights',
      'layer/2/params',
    ])
  })

  it('are the spline layers of a KAN, with what each gives', () => {
    const session = kanClassifier.with({ steps: 2 }).session(data, { key: key(3) })
    const fitted = kanClassifier
      .with({ steps: 2 })
      .fit(data, { key: key(3), logs: { 'layer/0/activations': Log({ detail: 'full' }) } })
    expect(layerPaths(session.contract)).toContain('layer/2/activations')
    expect(tensorSeries(fitted.run, 'layer/0/activations').length).toBeGreaterThan(0)
  })

  it('number the parts of a network that is not a flat Sequential, layer 0 being its first part, not the whole', () => {
    const paths = layerPaths(sequences.session(tokens, { key: key(3) }).contract)
    expect(paths).toContain('layer/0/weights')
    expect(paths).not.toContain('layer/0/activations')
    const nested = new Sequential(new Linear(2, 3), new Sequential(new ReLU(), new Linear(3, 1)))
    expect(layersOf(nested).map((l) => l.name)).toEqual(['0', '1.0', '1.1'])
    expect(layersOf(mlp([2, 3, 1])).map((l) => l.name)).toEqual(['0', '1', '2'])
  })

  it('are one for a module without parts', () => {
    const model = { children: () => [], params: {} } as unknown as Parameters<typeof layersOf>[0]
    expect(layersOf(model).map((l) => l.name)).toEqual([undefined])
  })
})

describe('what the training loop knows, asked for of an estimator fit', () => {
  it('reads the size of every update, step by step beside the loss', () => {
    const fitted = net
      .withObservables({ fit: { 'train/loss': true, 'updateNorm/*': true, 'updateRatio/*': true } })
      .fit(data, { key: key(3) })
    const ratios = fitted.observed['updateRatio/*']
    expect(toFlat(ratios.steps)).toEqual(toFlat(fitted.observed['train/loss'].steps))
    expect(Object.keys(ratios.values[0] ?? {})).toEqual([
      '0.bias',
      '0.weight',
      '2.bias',
      '2.weight',
      '4.bias',
      '4.weight',
    ])
    expect(Object.keys(fitted.observed['updateNorm/*'].values[0] ?? {})).toContain('total')
  })

  it('reads gradient norms, and shares of zeros by the path and kind of the layer', () => {
    const fitted = net
      .withObservables({ fit: { 'gradNorm/*': true, 'activation_zeros/*': Log({ every: 2 }) } })
      .fit(data, { key: key(3) })
    expect(Object.keys(fitted.observed['gradNorm/*'].values[0] ?? {})).toContain('2.weight')
    const zeros = fitted.observed['activation_zeros/*']
    expect(toFlat(zeros.steps)).toEqual([0, 2, 4])
    expect(Object.keys(zeros.values[0] ?? {})).toEqual(['0.linear', '1.relu', '2.linear', '3.relu', '4.linear'])
  })

  it('does so for a sequence model, every parameter by its path', () => {
    const fitted = sequences.withObservables({ fit: { 'updateRatio/*': true } }).fit(tokens, { key: key(3) })
    const last = fitted.observed['updateRatio/*'].values.at(-1) ?? {}
    expect(Object.keys(last)).toContain('layers.0.ffn_norm.weight')
    expect(Object.keys(last)).toContain('embed.weight')
  })

  it('changes neither the tape nor the fit when off', () => {
    const off = net.fit(data, { key: key(3) })
    const on = net.withObservables({ fit: 'all' }).fit(data, { key: key(3) })
    expect(on.params).toEqual(off.params)
    const [header] = off.run.events
    expect(JSON.stringify(header)).not.toContain('updateRatio')
    expect(off.run.events.some((e) => e.type === 'metric' && e.name.startsWith('updateRatio/'))).toBe(false)
  })
})
