import { describe, expect, it } from 'vitest'
import { xy } from '../../data/index.ts'
import { mse } from '../../losses/index.ts'
import { sgd } from '../../optim/index.ts'
import { foldIn, key, normal } from '../../random/index.ts'
import { matmul, tanh, tensor, toFlat, treeFlatten } from '../../tensor/index.ts'
import { mlp } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import type { Params } from '../module/module.ts'
import { type AdaptPretrainedOptions, adaptPretrained } from './adapt-pretrained.ts'

const features = normal(key(1), [40, 2])
const targets = tanh(matmul(features, tensor([[1.5], [-1]])))
const data = xy(features, targets)
const encoder = mlp([2, 6, 6], { key: key(2) })
const pretrained = encoder.params

const leaves = (p: unknown): number[] => treeFlatten(p).leaves.flatMap((l) => Array.from(toFlat(l)))
const distance = (a: unknown, b: unknown): number => {
  const [x, y] = [leaves(a), leaves(b)]
  return Math.sqrt(x.reduce((s, v, i) => s + (v - (y[i] as number)) ** 2, 0))
}

const base = (
  route: AdaptPretrainedOptions['route'],
  extra: Partial<AdaptPretrainedOptions> = {},
): AdaptPretrainedOptions => ({
  route,
  head: (k) => new Linear(6, 1, { key: k }),
  loss: (p, t) => mse(p, t),
  optimizer: (rate) => sgd({ learningRate: rate }),
  learningRate: 0.02,
  epochs: 30,
  pretrained,
  key: key(3),
  ...extra,
})

describe('adaptPretrained', () => {
  it('probe: the encoder stays exactly as it was, the head trains, the loss falls and the encoder is unfrozen after', () => {
    const out = adaptPretrained(encoder, data, base('probe'))
    expect(distance(out.model.params['0'], pretrained)).toBe(0)
    expect(distance(out.model.params['1'], new Linear(6, 1, { key: foldIn(key(3), 0) }).params)).toBeGreaterThan(1e-3)
    expect(out.losses.length).toBe(30)
    expect(out.losses[29] as number).toBeLessThan(out.losses[0] as number)
    expect(out.stages).toEqual([{ name: 'probe', start: 0, steps: 30 }])
    expect(out.probeHead).toBeUndefined()
    expect(encoder.trainable).toBe(true)
  })

  it('fine-tune: encoder and head both move from the pretrained start', () => {
    const out = adaptPretrained(encoder, data, base('fine-tune'))
    expect(distance(out.model.params['0'], pretrained)).toBeGreaterThan(1e-3)
    expect(out.losses[29] as number).toBeLessThan(out.losses[0] as number)
    expect(out.stages.map((s) => s.name)).toEqual(['fine-tune'])
  })

  it("probe then fine-tune: the second stage starts from the probe head, so its first loss does not exceed the probe's last", () => {
    const out = adaptPretrained(encoder, data, base('probe-then-fine-tune', { probeEpochs: 20, epochs: 10 }))
    expect(out.stages).toEqual([
      { name: 'probe', start: 0, steps: 20 },
      { name: 'fine-tune', start: 20, steps: 10 },
    ])
    expect(out.probeHead).toBeDefined()
    expect(out.losses[20] as number).toBeLessThanOrEqual(out.losses[19] as number)
    // The probe head is where the head stood before fine-tuning began: it has since moved.
    expect(distance(out.model.params['1'], out.probeHead)).toBeGreaterThan(0)
    // The same probe alone gives the same head.
    const probe = adaptPretrained(encoder, data, base('probe', { epochs: 20 }))
    expect(distance(probe.model.params['1'], out.probeHead)).toBeLessThan(1e-12)
  })

  it('scratch: starts from a fresh encoder, not the pretrained one', () => {
    const scratch = adaptPretrained(encoder, data, base('scratch'))
    const tuned = adaptPretrained(encoder, data, base('fine-tune'))
    expect(scratch.losses[0]).not.toBe(tuned.losses[0])
    expect(distance(scratch.model.params['0'], pretrained)).toBeGreaterThan(1e-2)
  })

  it("layer decay scales each layer's first step by decay^(L + 1 - l): 1/4 for layer 1 and 1/2 for layer 2 at 0.5, the head unchanged", () => {
    const one: AdaptPretrainedOptions = base('fine-tune', { epochs: 1 })
    const plain = adaptPretrained(encoder, data, one)
    const decayed = adaptPretrained(encoder, data, { ...one, layerDecay: 0.5 })
    const step = (r: ReturnType<typeof adaptPretrained>, path: readonly string[]): number[] => {
      const after = leaves(path.reduce<unknown>((p, k) => (p as Params)[k], r.model.params))
      const before = leaves(
        path.reduce<unknown>((p, k) => (p as Params)[k], { '0': pretrained, '1': plain.model.params['1'] }),
      )
      return after.map((v, i) => v - (before[i] as number))
    }
    // The head starts from a fresh draw, the same in both; compare the encoder layers' first steps.
    for (const [layer, factor] of [
      ['0', 0.25],
      ['2', 0.5],
    ] as const) {
      const [a, b] = [step(plain, ['0', layer]), step(decayed, ['0', layer])]
      expect(a.some((v) => Math.abs(v) > 1e-6)).toBe(true)
      a.forEach((v, i) => {
        expect(b[i] as number).toBeCloseTo(v * factor, 10)
      })
    }
  })

  it('refuses a layer decay outside (0, 1] and one with the probe route', () => {
    expect(() => adaptPretrained(encoder, data, base('fine-tune', { layerDecay: 0 }))).toThrow(/layerDecay/)
    expect(() => adaptPretrained(encoder, data, base('probe', { layerDecay: 0.5 }))).toThrow(/probe/)
  })
})
