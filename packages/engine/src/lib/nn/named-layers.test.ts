import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { tensor, toArray, toFlat } from '../tensor/index.ts'
import { tapContext } from '../trace/index.ts'
import { describe as draw, layerTable } from './describe.ts'
import { ReLU } from './module/activations.ts'
import { mlp, NamedSequential, Sequential } from './module/containers.ts'
import { Linear } from './module/layers.ts'
import { MaxPool1d } from './module/pooling.ts'
import { TransformerEncoderLayer } from './module/transformer.ts'
import { layerActivations, namedModules } from './named-layers.ts'

const net = (): NamedSequential =>
  new NamedSequential({
    fc1: new Linear(3, 4, { key: key(0) }),
    act: new ReLU(),
    stage: new Sequential(new Linear(4, 4, { key: key(1) })),
    pool: new MaxPool1d(2),
    fc2: new Linear(2, 2, { key: key(2) }),
  })

const x = tensor([
  [1, -2, 0.5],
  [0, 1, -1],
])

describe('NamedSequential', () => {
  it('keys parameters by name and runs the parts in order', () => {
    const m = net()
    expect(Object.keys(m.stateDict())).toContain('stage.0.weight')
    expect(m.outputShape([2, 3])).toEqual([2, 2])
    expect(m.forward(x).shape).toEqual([2, 2])
  })

  it('refuses names that would not read as a path', () => {
    expect(() => new NamedSequential({ 'a.b': new ReLU() })).toThrow(/without dots/)
    expect(() => new NamedSequential({ 1: new ReLU() })).toThrow(/not a number/)
  })

  it('taps the output of every part under its name, and declares what it taps', () => {
    const m = net()
    const taps = tapContext(true, { outputs: true })
    m.forward(x, { taps })
    expect([...taps.entries.keys()].sort()).toEqual([...m.tapNames()].sort())
    for (const name of ['fc1', 'act', 'stage', 'stage.0', 'pool', 'fc2'])
      expect(taps.entries.has(`${name}.output`)).toBe(true)
  })

  it('cuts after any part into a head and a tail that compose to the network', () => {
    const m = net()
    const whole = toFlat(m.forward(x))
    for (const name of m.names()) {
      const { head, tail } = m.split(name)
      expect(toFlat(tail(head(x)))).toEqual(whole)
    }
    expect(() => m.split('nothing')).toThrow(/the parts are fc1/)
  })

  it('has a row per part in the layer table and a node per part in the drawing', () => {
    expect(layerTable(net(), [2, 3]).map((r) => r.path)).toEqual(['fc1', 'act', 'stage.0', 'pool', 'fc2'])
    expect(draw(net(), [2, 3]).nodes.map((n) => n.label)).toContain('MaxPool1d')
  })
})

describe('layers by name', () => {
  it('lists every module with its path', () => {
    expect(namedModules(net()).map(([n]) => n)).toEqual(['fc1', 'act', 'stage', 'stage.0', 'pool', 'fc2'])
  })

  it('gives each layer the value the next one reads', () => {
    const m = mlp([3, 4, 2], { key: key(3) })
    const a = layerActivations(m, x)
    expect(Object.keys(a)).toEqual(['0', '1', '2'])
    expect(toArray(a['2'] as never)).toEqual(toArray(m.forward(x)))
    expect(toFlat(a['1'] as never)).toEqual(toFlat(a['0'] as never).map((v) => Math.max(v, 0)))
  })

  it('reaches the normalisations and linear layers inside a transformer layer, and every declared name fires', () => {
    const layer = new TransformerEncoderLayer(8, 2, { dimFeedforward: 12, batchFirst: true, dropout: 0, key: key(4) })
    const taps = tapContext(true, { outputs: true })
    layer.eval().forward(tensor([[[1, 0, 0, 0, 0, 0, 0, 1]]]), { taps })
    for (const name of ['linear1.output', 'linear2.output', 'norm1.output', 'norm2.output', 'self_attn.weights'])
      expect(taps.entries.has(name)).toBe(true)
  })
})
