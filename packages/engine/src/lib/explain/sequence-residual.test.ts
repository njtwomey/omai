import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { inductionHeads } from '../datasets/index.ts'
import { sequenceModelOf, sequenceModelTrainer } from '../networks/sequence-model.ts'
import { blocks } from '../nn/index.ts'
import { key, normal } from '../random/index.ts'
import { reshape, sliceAxis, toFlat, type Value } from '../tensor/index.ts'
import { attributionGraph } from './attribution-graph.ts'
import { headReadouts } from './head-readouts.ts'
import { lensDivergence, logitLens } from './lens.ts'
import { activationPatching, causalTrace, directLogitAttribution, logitDifference, pathPatching } from './patching.ts'
import { probeLayers } from './probing.ts'
import { residualModel } from './residual.ts'
import { collectMlpActivations } from './transcoder.ts'

const close = (got: Value, want: Value, digits = 12): void => {
  const a = toFlat(got)
  const b = toFlat(want)
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) expect(a[i] as number).toBeCloseTo(b[i] as number, digits)
}

const tokens = [
  [2, 3, 4, 5, 2, 3],
  [3, 2, 5, 4, 3, 2],
]
const prompt = tokens[0] as number[]

const model = (mixer: string, ffn: 'none' | 'gated', tied = true): blocks.SequenceModel =>
  new blocks.SequenceModel(8, 2, (dim, k) => blocks.sequenceMixers.make({ kind: mixer })(dim, k), {
    inputSize: 6,
    ...(tied ? {} : { outputSize: 7 }),
    ffn,
    key: key(1),
  })

describe('residualModel on a SequenceModel', () => {
  it.each(blocks.sequenceMixers.names)('rebuilds the logits of %s and splits them over its components', (mixer) => {
    for (const [ffn, tied] of [
      ['none', true],
      ['gated', false],
    ] as const) {
      const lm = model(mixer, ffn, tied)
      const m = residualModel(lm)
      const run = m.run(tokens)
      close(run.logits, lm.forward(tokens))
      expect(run.residual).toHaveLength(3)
      expect([...run.sites.keys()]).toEqual(m.sites)
      expect(m.sites.includes('layer1.mlp')).toBe(ffn === 'gated')
      expect(m.numHeads).toBe(mixer === 'attention' ? 2 : 0)
      expect(m.components).toContain(mixer === 'attention' ? 'layer1.head1' : 'layer1.attn')
      const split = directLogitAttribution(m, prompt, 2, 3)
      expect(split.total).toBeCloseTo(split.logitDifference, 9)
    }
  })

  it('refuses a model without an output per token', () => {
    const mixer = (dim: number): blocks.MambaBlock => new blocks.MambaBlock(dim)
    const pooled = new blocks.SequenceModel(8, 1, mixer, { inputSize: 6, pooling: 'last' })
    expect(() => residualModel(pooled)).toThrow('per position')
  })
})

describe('the interpretability tools on a fitted sequenceModelTrainer', () => {
  const { data } = generate(inductionHeads, { knobs: { n: 64, length: 8, symbols: 4 }, key: key(4) })
  const rows = { x: data.inputs, y: data.targets }
  const est = sequenceModelTrainer({ mixer: { kind: 'mamba', stateSize: 4 }, dim: 8, layers: 2, steps: 20 })
  const fitted = est.fit(rows, { key: key(5) })
  const net = sequenceModelOf(est.hyper, fitted.params)
  const opened = residualModel(net)

  it('the lens opens it: the last depth is what the model predicts', () => {
    const lens = logitLens(opened, prompt)
    const vocab = data.vocabulary.length
    expect(lens.logits.shape).toEqual([3, prompt.length, vocab])
    const predicted = fitted.predict?.([prompt]) as Value
    close(sliceAxis(lens.logits, 0, 2, 3), predicted)
    const kl = lensDivergence(opened, tokens)
    expect(kl).toHaveLength(3)
    expect(kl[2]).toBe(0)
    expect(kl[0]).toBeGreaterThan(0)
  })

  it('patching moves the metric, and patching a whole stream moves all of it', () => {
    const corrupted = [2, 3, 4, 5, 3, 2]
    const metric = logitDifference(2, 3)
    const r = activationPatching(opened, prompt, corrupted, { metric, positions: 'all' })
    expect(r.sites).toEqual(['embed', 'layer0.attn', 'layer0.out', 'layer1.attn', 'layer1.out'])
    expect(r.clean).not.toBeCloseTo(r.corrupted, 6)
    expect(toFlat(r.recovered)[r.sites.indexOf('layer1.out')]).toBeCloseTo(1, 10)
    const paths = pathPatching(opened, prompt, corrupted, ['embed', 'layer0.attn'], { metric })
    expect(paths.map((p) => p.sender)).toEqual(['embed', 'layer0.attn'])
    const traced = causalTrace(opened, prompt, { subject: [1], metric, key: key(2) })
    expect(Object.keys(traced.effects)).toEqual(['out', 'attn'])
  })

  it('probes read a property of the input layer by layer', () => {
    const flat = Array.from(toFlat(data.inputs), Number)
    const length = data.inputs.shape[1] as number
    const all = Array.from({ length: data.inputs.shape[0] as number }, (_, i) =>
      flat.slice(i * length, (i + 1) * length),
    )
    const run = opened.run(all)
    const layers = run.residual.map((r) => reshape(r, [-1, opened.dim]))
    const probes = probeLayers(layers, flat, { key: key(3) })
    // The token itself is read from the embeddings without fail.
    expect(probes.accuracy[0]).toBe(1)
    expect(probes.accuracy).toHaveLength(3)
  })

  it('opens the network as it stood at any step, so the lens can follow training', () => {
    const session = est.session(rows, { key: key(5) })
    session.advance()
    const at = (t: number): number[] =>
      lensDivergence(residualModel(sequenceModelOf(est.hyper, session.fittedAt(t).params)), tokens)
    expect(at(20)).toEqual(lensDivergence(opened, tokens))
    expect(at(0)).not.toEqual(at(20))
  })

  it('reads heads, circuits and feed-forwards where the model has them', () => {
    const attention = residualModel(model('attention', 'gated'))
    expect(headReadouts(attention, prompt).weights.shape).toEqual([2, 2, 6, 6])
    expect(attention.circuit().blocks[0]?.ov.shape).toEqual([2, 8, 8])
    const transcoder = {
      encoder: normal(key(6), [8, 4]),
      encoderBias: normal(key(7), [4]),
      decoder: normal(key(8), [4, 8]),
      decoderBias: normal(key(9), [8]),
    }
    const graph = attributionGraph(attention, [transcoder, transcoder], prompt)
    expect(graph.nodes.some((n) => n.kind === 'logit')).toBe(true)
    expect(collectMlpActivations(attention, tokens, 1).inputs.shape).toEqual([12, 8])
    expect(() => opened.circuit()).toThrow('attention heads')
    expect(() => headReadouts(opened, prompt)).toThrow('no attention heads')
    expect(() => collectMlpActivations(opened, tokens, 0)).toThrow('no feed-forward')
  })
})
