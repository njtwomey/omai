import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { blocks } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { eye, mul, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { decodeState, encodeState, runAlgorithm } from '../trace/index.ts'
import { jumpRelu, unitRows } from './_sparse-code.ts'
import { residualModel } from './residual.ts'
import { dictionaryRecovery } from './sae.ts'
import {
  collectMlpActivations,
  crossLayerTranscoderAlgorithm,
  crossLayerTranscoderDecode,
  transcoderAlgorithm,
  transcoderDecode,
  transcoderEncode,
} from './transcoder.ts'

// A block that maps four sparse input features to three output directions.
const outDirections = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
  [0.6, 0.8, 0],
]
const rows = 60
const mag = (i: number): number => 0.5 + ((i * 7) % 10) / 10
const x = tensor(Array.from({ length: rows }, (_, i) => [0, 1, 2, 3].map((j) => (i % 4 === j ? mag(i) : 0))))
const y = tensor(Array.from({ length: rows }, (_, i) => (outDirections[i % 4] as number[]).map((v) => v * mag(i))))

describe('transcoderAlgorithm', () => {
  it('learns the output directions of a block, which differ in width from its inputs (top-k)', () => {
    // Twice as many features as directions, so every direction finds one.
    const alg = transcoderAlgorithm(x, y, { features: 8, sparsity: 'topk', k: 1, steps: 250, learningRate: 0.03 })
    const r = runAlgorithm(alg, { maxSteps: 250, seed: 1 })
    expect(r.state.reconstruction).toBeLessThan(0.05)
    expect(r.state.l0).toBeLessThanOrEqual(1)
    expect(r.state.params.decoder.shape).toEqual([8, 3])
    expect(r.state.params.encoder.shape).toEqual([4, 8])
    expect(dictionaryRecovery(outDirections, r.state.params.decoder).mean).toBeGreaterThan(0.95)
    // Decoder rows are unit length.
    const dec = toFlat(r.state.params.decoder)
    for (let j = 0; j < 8; j++) expect(Math.hypot(...Array.from(dec.slice(j * 3, j * 3 + 3)))).toBeCloseTo(1, 10)
    // The code reproduces the output through the decoder.
    const f = transcoderEncode(r.state.params, x, { sparsity: 'topk', k: 1 })
    const yhat = toFlat(transcoderDecode(r.state.params, f))
    const target = toFlat(y)
    let err = 0
    for (let i = 0; i < target.length; i++) err += ((target[i] as number) - (yhat[i] as number)) ** 2
    expect(err / rows).toBeCloseTo(r.state.reconstruction, 8)
  })
  it('learns it with an L1 penalty and with JumpReLU thresholds', () => {
    const l1 = runAlgorithm(
      transcoderAlgorithm(x, y, { features: 8, steps: 250, learningRate: 0.03, l1Coefficient: 0.05 }),
      { maxSteps: 250, seed: 2 },
    ).state
    // Eight features are on offer and a row needs about one of them.
    expect(l1.reconstruction).toBeLessThan(0.05)
    expect(l1.l0).toBeLessThan(2.5)
    const jump = runAlgorithm(
      transcoderAlgorithm(x, y, {
        features: 8,
        sparsity: 'jumprelu',
        steps: 250,
        learningRate: 0.03,
        l0Coefficient: 0.01,
      }),
      { maxSteps: 250, seed: 3 },
    ).state
    expect(jump.params.logThreshold?.shape).toEqual([8])
    expect(jump.reconstruction).toBeLessThan(0.05)
    expect(jump.l0).toBeLessThan(2.5)
    expect(toFlat(jump.params.logThreshold as Value).every(Number.isFinite)).toBe(true)
  })
  it('serialises its state and refuses mismatched rows', () => {
    const alg = transcoderAlgorithm(x, y, { features: 3, steps: 5, batchSize: 20 })
    const r = runAlgorithm(alg, { maxSteps: 3, seed: 4 })
    const back = decodeState(alg, encodeState(alg, r.state) as never)
    expect(back?.step).toBe(3)
    expect(() => transcoderAlgorithm(x, tensor([[1, 2]]), { features: 2 })).toThrow(/same rows/)
    expect(() => transcoderAlgorithm(x, y, { features: 0 })).toThrow(/features/)
  })
})

describe('jumpRelu', () => {
  it('has the plain values, the exact gradient in z and straight-through gradients in the threshold', () => {
    const z = tensor([[0.52, 0.2, 1]])
    const logTheta = tensor([Math.log(0.5), Math.log(0.5), Math.log(0.5)])
    const j = jumpRelu(z, logTheta, 0.1)
    expect(toArray(j.code)).toEqual([[0.52, 0, 1]])
    expect(toArray(j.active)).toEqual([[1, 0, 1]])
    // d code / d log theta: theta (-theta / eps) inside the window around the jump (z = 0.52), zero elsewhere.
    const gTheta = toFlat(grad((t: Value) => sum(jumpRelu(z, t, 0.1).code))(logTheta))
    expect(gTheta[0]).toBeCloseTo(0.5 * (-0.5 / 0.1), 12)
    expect(gTheta[1]).toBe(0)
    expect(gTheta[2]).toBe(0)
    const gActive = toFlat(grad((t: Value) => sum(jumpRelu(z, t, 0.1).active))(logTheta))
    expect(gActive[0]).toBeCloseTo(0.5 * (-1 / 0.1), 12)
    // d code / d z is the mask.
    expect(Array.from(toFlat(grad((v: Value) => sum(jumpRelu(v, logTheta, 0.1).code))(z)))).toEqual([1, 0, 1])
  })
  it('scales rows to unit length and leaves a zero row alone', () => {
    expect(
      toArray(
        unitRows(
          tensor([
            [3, 4],
            [0, 0],
          ]),
        ),
      ),
    ).toEqual([
      [0.6, 0.8],
      [0, 0],
    ])
    expect(toArray(mul(unitRows(eye(2)), 2))).toEqual([
      [2, 0],
      [0, 2],
    ])
  })
})

describe('collectMlpActivations', () => {
  const lm = new blocks.TransformerLM(7, 8, 2, 2, { key: key(1) })
  const model = residualModel(lm)
  it('gathers the input and output of one block over every token of the corpus', () => {
    const corpus = [
      [1, 2, 3],
      [4, 5],
      [6, 0, 1, 2],
    ]
    const r = collectMlpActivations(model, corpus, 1)
    expect(r.inputs.shape).toEqual([9, 8])
    expect(r.outputs.shape).toEqual([9, 8])
    // The first three rows are the first prompt's sites.
    const run = model.run([[1, 2, 3]])
    expect(Array.from(toFlat(r.inputs).slice(0, 24))).toEqual(
      Array.from(toFlat(run.sites.get('layer1.mlpin') as Value)),
    )
    expect(Array.from(toFlat(r.outputs).slice(0, 24))).toEqual(Array.from(toFlat(run.sites.get('layer1.mlp') as Value)))
    // The stream after the block is the stream after attention plus the feed-forward output.
    const mid = toFlat(run.sites.get('layer1.mid') as Value)
    const out = toFlat(run.sites.get('layer1.out') as Value)
    const mlp = toFlat(run.sites.get('layer1.mlp') as Value)
    for (let i = 0; i < out.length; i++) expect(out[i]).toBeCloseTo((mid[i] as number) + (mlp[i] as number), 12)
    expect(() => collectMlpActivations(model, corpus, 2)).toThrow(/block/)
    expect(() => collectMlpActivations(model, [], 0)).toThrow(/empty/)
  })
})

describe('crossLayerTranscoderAlgorithm', () => {
  it('decodes each layer from its own and the earlier layers codes', () => {
    // Two layers of width 2, one feature each: layer 0's feature writes (1, 0) to layer 0 and (0, 2) to layer 1.
    const p = {
      encoders: [tensor([[1], [0]]), tensor([[0], [1]])],
      encoderBiases: [tensor([0]), tensor([0])],
      decoders: [[tensor([[1, 0]]), tensor([[0, 2]])], [tensor([[3, 0]])]],
      decoderBiases: [tensor([0.5, 0]), tensor([0, 0.25])],
    }
    const [o0, o1] = crossLayerTranscoderDecode(p, [[[2]], [[4]]])
    expect(toArray(o0 as Value)).toEqual([[2.5, 0]])
    // Layer 1: bias + 2 * (0, 2) from layer 0 + 4 * (3, 0) from layer 1.
    expect(toArray(o1 as Value)).toEqual([[12, 4.25]])
  })
  it('trains with a feature that writes to several layers and keeps its decoder rows jointly unit length', () => {
    const inputs = [x, x]
    const outputs = [y, y]
    const alg = crossLayerTranscoderAlgorithm(inputs, outputs, {
      features: 4,
      sparsity: 'topk',
      k: 1,
      steps: 120,
      learningRate: 0.03,
    })
    const first = runAlgorithm(alg, { maxSteps: 1, seed: 5 }).state
    const later = runAlgorithm(alg, { maxSteps: 120, seed: 5 }).state
    expect(later.reconstruction).toBeLessThan(first.reconstruction)
    expect(later.reconstruction).toBeLessThan(0.1)
    const d = later.params.decoders
    expect(d.length).toBe(2)
    expect((d[0] as readonly Value[]).length).toBe(2)
    expect((d[1] as readonly Value[]).length).toBe(1)
    for (let j = 0; j < 4; j++) {
      let total = 0
      for (const m of d[0] as readonly Value[])
        total += toFlat(m)
          .slice(j * 3, j * 3 + 3)
          .reduce((a, b) => a + b * b, 0)
      expect(total).toBeCloseTo(1, 10)
    }
    expect(() => crossLayerTranscoderAlgorithm([x], [y, y], { features: 2 })).toThrow(/one input and one output/)
  })
})
