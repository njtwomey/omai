import { describe, expect, it } from 'vitest'
import { checkPrimitive } from '../../autodiff/index.ts'
import { dirichletEnergy, karateClubGraph } from '../../graph/index.ts'
import { key, normal } from '../../random/index.ts'
import { item, square, sum, take, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { tapContext } from '../../trace/index.ts'
import { gatConv, gcnConv, ginConv, pairNorm, sageConv } from '../functional/graph.ts'
import { GATConv, GATv2Conv, GCNConv, GINConv, PairNorm, SAGEConv } from './graph.ts'
import { Linear } from './layers.ts'
import { InducedSetAttentionBlock, PoolingByMultiheadAttention, SetAttentionBlock } from './sets.ts'

const n = (seed: number, shape: number[]): Value => normal(key(seed), shape)
const EI = [
  [0, 1, 2, 3, 0],
  [1, 2, 0, 0, 3],
]
const x = n(0, [4, 3])

describe('graph modules', () => {
  it('tap their node features, and a deep GCN smooths them layer by layer', () => {
    const graph = karateClubGraph()
    const source = graph.edges.map((e) => e.source)
    const target = graph.edges.map((e) => e.target)
    const edgeIndex = tensor([source.concat(target), target.concat(source)], { dtype: 'int32' })
    const taps = tapContext(true, { outputs: true })
    let h: Value = n(30, [graph.n, 16])
    for (let l = 0; l < 8; l++) {
      const conv = new GCNConv(16, 16, { key: key(31 + l) })
      h = conv.forward({ x: h, edgeIndex }, { taps, path: String(l) })
      expect(conv.tapNames()).toEqual(['output'])
    }
    expect([...taps.entries.keys()]).toEqual(['0', '1', '2', '3', '4', '5', '6', '7'].map((l) => `${l}.output`))
    expect(toFlat(taps.entries.get('7.output')?.value as Value)).toEqual(toFlat(h))
    // The energy of the features relative to their size: how much neighbours still differ.
    const roughness = [...taps.entries.values()].map(
      (v) => item(dirichletEnergy(graph, v.value, { normalisation: 'gcn' })) / item(sum(square(v.value))),
    )
    for (let l = 1; l < 6; l++) expect(roughness[l]).toBeLessThan(roughness[l - 1] as number)
    expect(roughness[7]).toBeLessThan(0.1 * (roughness[0] as number))
    const sage = new SAGEConv(3, 2, { key: key(40) })
    const one = tapContext(true, { outputs: true })
    const y = sage.forward({ x, edgeIndex: EI }, { taps: one, path: 'sage' })
    expect(toFlat(one.entries.get('sage.output')?.value as Value)).toEqual(toFlat(y))
    const quiet = tapContext()
    sage.forward({ x, edgeIndex: EI }, { taps: quiet })
    new GCNConv(3, 2).forward({ x, edgeIndex: EI }, { taps: quiet })
    expect([...quiet.entries.keys()]).toEqual([])
  })

  it('GATv2Conv applies the v2 variant of gatConv with lin_l, lin_r and att; PairNorm applies pairNorm', () => {
    const v2 = new GATv2Conv(3, 2, { heads: 2, key: key(20) })
    expect(Object.keys(v2.stateDict())).toEqual([
      'att',
      'bias',
      'lin_l.bias',
      'lin_l.weight',
      'lin_r.bias',
      'lin_r.weight',
    ])
    const p = v2.params as Record<string, Record<string, Value>>
    const taps = tapContext()
    const y = v2.forward({ x, edgeIndex: EI }, { taps, path: 'v2' })
    expect(taps.entries.get('v2.attention')?.value.shape).toEqual([9, 2])
    const want = gatConv(
      x,
      EI,
      {
        weight: p['lin_l']?.['weight'] as Value,
        biasSrc: p['lin_l']?.['bias'] as Value,
        weightDst: p['lin_r']?.['weight'] as Value,
        biasDst: p['lin_r']?.['bias'] as Value,
        att: v2.params['att'] as Value,
        bias: v2.params['bias'] as Value,
      },
      { heads: 2, variant: 'v2' },
    ).output
    expect(toFlat(y)).toEqual(toFlat(want))
    expect(Object.keys(new GATv2Conv(3, 2, { shareWeights: true, bias: false }).stateDict())).toEqual([
      'att',
      'lin_l.weight',
    ])
    expect(toFlat(new PairNorm({ scale: 3 }).forward(x))).toEqual(toFlat(pairNorm(x, { scale: 3 })))
  })

  it('apply their functional forms with PyTorch Geometric parameter names', () => {
    const gcn = new GCNConv(3, 2, { key: key(1) })
    expect(Object.keys(gcn.stateDict())).toEqual(['bias', 'lin.weight'])
    expect(toFlat(gcn.forward({ x, edgeIndex: EI }))).toEqual(
      toFlat(
        gcnConv(x, EI, (gcn.params['lin'] as Record<string, Value>)['weight'] as Value, {
          bias: gcn.params['bias'] as Value,
        }),
      ),
    )
    const gat = new GATConv(3, 2, { heads: 2, key: key(2) })
    expect(Object.keys(gat.stateDict())).toEqual(['att_dst', 'att_src', 'bias', 'lin.weight'])
    const taps = tapContext()
    const y = gat.forward({ x, edgeIndex: EI }, { taps, path: 'gat' })
    expect(y.shape).toEqual(gat.outputShape(x.shape))
    expect(taps.entries.get('gat.attention')?.value.shape).toEqual([9, 2])
    const p = gat.params as Record<string, Value>
    expect(toFlat(y)).toEqual(
      toFlat(
        gatConv(
          x,
          EI,
          {
            weight: (p['lin'] as unknown as Record<string, Value>)['weight'] as Value,
            attSrc: p['att_src'] as Value,
            attDst: p['att_dst'] as Value,
            bias: p['bias'] as Value,
          },
          { heads: 2 },
        ).output,
      ),
    )
    expect(new GATConv(3, 2, { heads: 3, concat: false }).forward({ x, edgeIndex: EI }).shape).toEqual([4, 2])
    const sage = new SAGEConv(3, 2, { aggregate: 'max', key: key(3) })
    expect(sage.forward({ x, edgeIndex: EI }).shape).toEqual([4, 2])
    expect(Object.keys(new SAGEConv(3, 2, { rootWeight: false, bias: false }).stateDict())).toEqual(['lin_l.weight'])
    const lin = new Linear(3, 2, { key: key(4) })
    const gin = new GINConv(lin, { eps: 0.5, trainEps: true })
    expect(toFlat(gin.forward({ x, edgeIndex: EI }))).toEqual(toFlat(ginConv(x, EI, (h) => lin.forward(h), 0.5)))
    expect(gin.outputShape([4, 3])).toEqual([4, 2])
  })

  it('pass the gradient conformance check in their parameters', () => {
    const gcn = new GCNConv(3, 2, { key: key(5) })
    const w = (gcn.params['lin'] as Record<string, Value>)['weight'] as Value
    expect(
      checkPrimitive(
        (ww) =>
          gcn.apply(
            { lin: { weight: ww }, bias: gcn.params['bias'] },
            { x, edgeIndex: EI, edgeWeight: [1, 2, 1, 0.5, 1] },
          ),
        [w],
      ).failures,
    ).toEqual([])
    const sage = new SAGEConv(3, 2, { key: key(6) })
    const l = sage.params['lin_l'] as Record<string, Value>
    expect(
      checkPrimitive(
        (ww) => sageConv(x, EI, { weightNeighbour: ww, biasNeighbour: l['bias'] as Value }),
        [l['weight'] as Value],
      ).failures,
    ).toEqual([])
  })
})

describe('set modules', () => {
  const s = n(7, [2, 5, 4])
  it('keep their shapes, mask padding and are equivariant or invariant', () => {
    const sabm = new SetAttentionBlock(4, 2, { key: key(8) })
    const order = [2, 4, 0, 1, 3]
    const permuted = take(s, order, 1)
    expect(toFlat(take(sabm.forward(s), order, 1)).map((v) => Math.round(v * 1e9))).toEqual(
      toFlat(sabm.forward(permuted)).map((v) => Math.round(v * 1e9)),
    )
    const isabm = new InducedSetAttentionBlock(4, 2, 3, { key: key(9) })
    expect(isabm.forward(s).shape).toEqual([2, 5, 4])
    const pmam = new PoolingByMultiheadAttention(4, 1, 2, { key: key(10), layerNorm: false })
    expect(pmam.forward(s).shape).toEqual(pmam.outputShape(s.shape))
    expect(toFlat(pmam.forward(permuted)).map((v) => Math.round(v * 1e9))).toEqual(
      toFlat(pmam.forward(s)).map((v) => Math.round(v * 1e9)),
    )
    const mask = tensor(
      [
        [true, true, false, false, false],
        [true, true, true, true, true],
      ],
      { dtype: 'bool' },
    )
    expect(sabm.forward({ x: s, mask }).shape).toEqual([2, 5, 4])
    expect(Object.keys(sabm.stateDict())).toContain('mab.attn.in_proj_weight')
    expect(() => new SetAttentionBlock(5, 2)).toThrow()
  })
})
