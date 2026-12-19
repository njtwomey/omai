import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import type { Tensor } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { type GraphLevelParams, graphClassifier } from './graph-classification.ts'

type Decoded = Record<string, unknown>

/** The weights of the reference's pooling, as the estimator holds them. */
function poolWeights(kind: string, w: Tensor[]) {
  if (kind === 'attention') return { gate: { weight: w[0], bias: w[1] } }
  if (kind === 'topk') return { score: w[0] }
  if (kind === 'diffpool')
    return { assign: { lin: { weight: w[0] }, bias: w[1] }, coarse: { weight: w[2], bias: w[3] } }
  return {}
}

/** The weights of the reference, as the network of the estimator holds them. */
function weightsOf(layer: string, convs: Tensor[][], pooling: object, head: Tensor[]) {
  // A list of [weight, bias, weight, bias] is a two-layer network; the ReLU between them has no weights.
  const two = ([w0, b0, w1, b1]: Tensor[]) => ({ 0: { weight: w0, bias: b0 }, 2: { weight: w1, bias: b1 } })
  const conv = convs.map((w) => (layer === 'gcn' ? { lin: { weight: w[0] }, bias: w[1] } : { nn: two(w) }))
  return { conv: Object.fromEntries(conv.map((c, i) => [String(i), c])), pool: pooling, head: two(head) }
}

describe('the forward pass of the graph classifier against torch, one graph at a time', () => {
  for (const c of loadFixture('networks/graph_classification').cases) {
    it(c.name, () => {
      const p = c.params as Decoded
      const layer = p['layer'] as string
      const convs = (p['conv'] as unknown[][]).map((ws) => ws.map((w) => decode(w as never) as Tensor))
      const head = (p['head'] as unknown[]).map((w) => decode(w as never) as Tensor)
      const x = decode(c.inputs[0] as never) as Tensor
      const hidden = p['hidden'] as number
      const kind = p['pooling'] as string
      const pool = poolWeights(
        kind,
        (p['pool'] as unknown[]).map((w) => decode(w as never) as Tensor),
      )
      const pooling = kind === 'diffpool' ? { kind, clusters: 2 } : { kind }
      const params: GraphLevelParams = {
        weights: stateToJson(weightsOf(layer, convs, pool, head) as never),
        inputs: 'features',
        inWidth: 3,
        layer: { kind: layer },
        layers: p['layers'] as number,
        hidden,
        pooling,
        classes: [0, 1, 2],
      }
      const fitted = graphClassifier().withObservables({ predict: 'all' }).revive(params)
      const q = fitted.query(x)
      const out = c.output as unknown as Record<string, never>
      for (const name of ['logits', 'nodes', 'weights'] as const)
        expectMatches(q.observed[`query/${name}`], out[name] as never, 1e-11, 1e-11, `${c.name} ${name}`)
      if (kind === 'diffpool')
        for (const name of ['assignment', 'coarse'] as const)
          expectMatches(q.observed[`query/${name}`], out[name] as never, 1e-11, 1e-11, `${c.name} ${name}`)
      expect(q.predicted.shape).toEqual([3])
    })
  }
})
