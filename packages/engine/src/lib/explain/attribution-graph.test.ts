import { describe, expect, it } from 'vitest'
import { blocks } from '../nn/index.ts'
import { key, normal } from '../random/index.ts'
import { matmul, mul, sliceAxis, tensor, toFlat, type Value, zeros } from '../tensor/index.ts'
import { type AttributionGraph, attributionGraph, pruneAttributionGraph } from './attribution-graph.ts'
import { plantedCopyCircuit } from './planted.ts'
import { residualModel } from './residual.ts'
import type { TranscoderParams } from './transcoder.ts'

const randomTranscoders = (layers: number, dim: number, features: number, seed: number): TranscoderParams[] =>
  Array.from({ length: layers }, (_, l) => ({
    encoder: mul(normal(key(seed + 10 * l), [dim, features]), 0.7),
    encoderBias: mul(normal(key(seed + 10 * l + 1), [features]), 0.1),
    decoder: normal(key(seed + 10 * l + 2), [features, dim]),
    decoderBias: zeros([dim]),
  }))

/** The edges into each node, summed. */
const incoming = (g: AttributionGraph): Map<string, number> => {
  const sums = new Map<string, number>()
  for (const e of g.edges) sums.set(e.to, (sums.get(e.to) ?? 0) + e.weight)
  return sums
}

const tokens = [1, 4, 2, 5, 3]
const variants = {
  'rms norm, shared key-value heads': new blocks.TransformerLM(7, 8, 2, 2, { numKvHeads: 1, key: key(1) }),
  'layer norm, three blocks': new blocks.TransformerLM(7, 8, 3, 2, { norm: 'layer', key: key(2) }),
}

describe.each(Object.entries(variants))('attributionGraph, %s', (_, lm) => {
  const model = residualModel(lm)
  const tcs = randomTranscoders(model.numLayers, 8, 6, 7)
  const g = attributionGraph(model, tcs, tokens)
  const sums = incoming(g)
  const run = model.run([tokens])

  it('has edges into every feature that sum to its pre-activation less the encoder bias', () => {
    const features = g.nodes.filter((n) => n.kind === 'feature')
    expect(features.length).toBeGreaterThan(10)
    for (const n of features) {
      const tc = tcs[n.layer] as TranscoderParams
      const x = sliceAxis(
        sliceAxis(run.sites.get(`layer${n.layer}.mlpin`) as Value, 1, n.position, n.position + 1),
        0,
        0,
        1,
      )
      const pre = toFlat(matmul(x, tc.encoder))[n.feature as number] as number
      // The feature is active, so its activation is the pre-activation, bias included.
      expect(n.activation).toBeCloseTo(pre + (toFlat(tc.encoderBias)[n.feature as number] as number), 10)
      expect(sums.get(n.id) ?? 0).toBeCloseTo(pre, 9)
    }
  })

  it('has edges into every logit that sum to the logit, and the outputs cover 95% of the probability', () => {
    const logits = g.nodes.filter((n) => n.kind === 'logit')
    expect(logits.length).toBeGreaterThan(0)
    const last = toFlat(run.logits).slice((tokens.length - 1) * 7)
    let mass = 0
    for (const n of logits) {
      expect(n.activation).toBeCloseTo(last[n.token as number] as number, 12)
      expect(sums.get(n.id) ?? 0).toBeCloseTo(n.activation, 9)
      mass += n.probability as number
    }
    expect(mass).toBeGreaterThanOrEqual(0.95)
    const one = attributionGraph(model, tcs, tokens, { outputs: [3] })
    expect(one.nodes.filter((n) => n.kind === 'logit').map((n) => n.id)).toEqual(['logit:3'])
  })

  it('only has edges that run forward through the blocks and never backwards in position', () => {
    const byId = new Map(g.nodes.map((n) => [n.id, n]))
    for (const e of g.edges) {
      const from = byId.get(e.from)
      const to = byId.get(e.to)
      expect(from).toBeDefined()
      expect(to).toBeDefined()
      expect(from?.layer).toBeLessThan(to?.layer as number)
      expect(from?.position).toBeLessThanOrEqual(to?.position as number)
      expect(to?.kind === 'feature' || to?.kind === 'logit').toBe(true)
      expect(e.weight).not.toBe(0)
    }
    // Features of the first block read the embeddings and nothing else.
    for (const e of g.edges) if (e.to.startsWith('feature:0:')) expect(e.from.startsWith('embed:')).toBe(true)
  })
})

describe('attributionGraph on the planted copy circuit', () => {
  const planted = plantedCopyCircuit()
  const model = residualModel(planted.lm)
  // A transcoder with no active features: the model's feed-forward block writes nothing either.
  const tc: TranscoderParams = {
    encoder: zeros([6, 2]),
    encoderBias: zeros([2]),
    decoder: zeros([2, 6]),
    decoderBias: zeros([6]),
  }
  it('traces a name the prompt contains from its position to its logit through the copying head', () => {
    // Prompt: name 0, filler 4, filler 5. Head 0 copies the name at position 0 to the last position.
    const g = attributionGraph(model, [tc], [0, 4, 5], { outputs: [0, 1] })
    expect(g.nodes.filter((n) => n.kind === 'feature').length).toBe(0)
    const weight = (from: string, to: string): number =>
      g.edges.find((e) => e.from === from && e.to === to)?.weight ?? 0
    // Name 0 at position 0 raises the logit of 0 at the last position, and name 1 is not in the prompt.
    expect(weight('embed:0', 'logit:0')).toBeGreaterThan(0.1)
    expect(weight('embed:0', 'logit:1')).toBe(0)
    // The own token reaches the logit through the residual stream: the filler 5 has no logit among the outputs.
    const total = incoming(g)
    expect(total.get('logit:0')).toBeCloseTo(g.nodes.find((n) => n.id === 'logit:0')?.activation as number, 9)
    expect(total.get('logit:1') ?? 0).toBeCloseTo(g.nodes.find((n) => n.id === 'logit:1')?.activation as number, 9)
  })
  it('refuses the wrong number of transcoders and an empty prompt', () => {
    expect(() => attributionGraph(model, [], [0, 1])).toThrow(/one transcoder per block/)
    expect(() => attributionGraph(model, [tc], [])).toThrow(/empty/)
    expect(() => attributionGraph(model, [tc], [0, 1], { outputs: [99] })).toThrow(/no output token/)
    expect(tensor([0]).shape).toEqual([1])
  })
})

describe('pruneAttributionGraph', () => {
  // e feeds f1 (weight 3) and f2 (1); the logit reads f1 (2), f2 (1) and e (1). Normalised by what each target receives:
  // A[f1][e] = 1, A[f2][e] = 1, A[logit][f1] = 0.5, A[logit][f2] = 0.25, A[logit][e] = 0.25. The influence of e on the logit
  // over every path is 0.25 + 0.5 + 0.25 = 1, of f1 0.5 and of f2 0.25.
  const node = (
    id: string,
    kind: 'embedding' | 'feature' | 'logit',
    layer: number,
  ): AttributionGraph['nodes'][number] => ({
    id,
    kind,
    layer,
    position: 0,
    activation: 1,
    ...(kind === 'logit' ? { probability: 1 } : {}),
  })
  const graph: AttributionGraph = {
    tokens: [0],
    numLayers: 1,
    nodes: [node('e', 'embedding', -1), node('f1', 'feature', 0), node('f2', 'feature', 0), node('l', 'logit', 1)],
    edges: [
      { from: 'e', to: 'f1', weight: 3 },
      { from: 'e', to: 'f2', weight: -1 },
      { from: 'f1', to: 'l', weight: 2 },
      { from: 'f2', to: 'l', weight: 1 },
      { from: 'e', to: 'l', weight: -1 },
    ],
  }
  it('measures influence over all paths from the unsigned, normalised adjacency', () => {
    const p = pruneAttributionGraph(graph, { nodeThreshold: 1, edgeThreshold: 1 })
    const influence = Object.fromEntries(p.nodes.map((n) => [n.id, n.influence]))
    expect(influence['e']).toBeCloseTo(1, 12)
    expect(influence['f1']).toBeCloseTo(0.5, 12)
    expect(influence['f2']).toBeCloseTo(0.25, 12)
    expect(influence['l']).toBeCloseTo(1, 12)
    // Edge importance: share of the target's input times the target's influence.
    const score = (from: string, to: string): number =>
      p.edges.find((e) => e.from === from && e.to === to)?.score ?? Number.NaN
    expect(score('e', 'f1')).toBeCloseTo(0.5, 12)
    expect(score('e', 'f2')).toBeCloseTo(0.25, 12)
    expect(score('f1', 'l')).toBeCloseTo(0.5, 12)
    expect(score('f2', 'l')).toBeCloseTo(0.25, 12)
    expect(score('e', 'l')).toBeCloseTo(0.25, 12)
    expect(p.edges.length).toBe(5)
  })
  it('keeps nodes up to the cumulative influence threshold and the edges between them', () => {
    // Influence 1, 0.5, 0.25 of 1.75 in total: e holds 0.571, e and f1 hold 0.857.
    const half = pruneAttributionGraph(graph, { nodeThreshold: 0.5, edgeThreshold: 1 })
    expect(half.nodes.map((n) => n.id)).toEqual(['e', 'l'])
    expect(half.edges.map((e) => `${e.from}>${e.to}`)).toEqual(['e>l'])
    const most = pruneAttributionGraph(graph, { nodeThreshold: 0.8, edgeThreshold: 1 })
    expect(most.nodes.map((n) => n.id)).toEqual(['e', 'f1', 'l'])
    expect(most.edges.map((e) => `${e.from}>${e.to}`)).toEqual(['e>f1', 'e>l', 'f1>l'])
    // Among the three kept edges (0.5, 0.25, 0.5) a threshold of 0.7 of their total 1.25 takes the two of 0.5.
    const fewer = pruneAttributionGraph(graph, { nodeThreshold: 0.8, edgeThreshold: 0.7 })
    expect(fewer.edges.map((e) => `${e.from}>${e.to}`)).toEqual(['e>f1', 'f1>l'])
    expect(fewer.nodes.map((n) => n.id)).toEqual(['e', 'f1', 'l'])
  })
  it('keeps the outputs of a graph with no edges and refuses bad thresholds', () => {
    const lonely = pruneAttributionGraph({ ...graph, edges: [] })
    expect(lonely.nodes.map((n) => n.id)).toEqual(['l'])
    expect(() => pruneAttributionGraph(graph, { nodeThreshold: 0 })).toThrow(/thresholds/)
    expect(() => pruneAttributionGraph(graph, { edgeThreshold: 1.5 })).toThrow(/thresholds/)
  })
  it('prunes a real graph to fewer nodes while keeping every output', () => {
    const lm = new blocks.TransformerLM(7, 8, 2, 2, { key: key(1) })
    const model = residualModel(lm)
    const full = attributionGraph(model, randomTranscoders(2, 8, 6, 7), tokens)
    const pruned = pruneAttributionGraph(full, { nodeThreshold: 0.6, edgeThreshold: 0.9 })
    expect(pruned.nodes.length).toBeLessThan(full.nodes.length)
    expect(pruned.edges.length).toBeLessThan(full.edges.length)
    expect(pruned.nodes.filter((n) => n.kind === 'logit').length).toBe(
      full.nodes.filter((n) => n.kind === 'logit').length,
    )
    const ids = new Set(pruned.nodes.map((n) => n.id))
    for (const e of pruned.edges) {
      expect(ids.has(e.from)).toBe(true)
      expect(ids.has(e.to)).toBe(true)
    }
  })
})
