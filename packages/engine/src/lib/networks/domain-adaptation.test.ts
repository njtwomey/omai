import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { coral, crossEntropy, mmd } from '../losses/index.ts'
import { Linear, type Params } from '../nn/index.ts'
import { adam, applyUpdates } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { add, item, mul, tensor, toFlat, type Value } from '../tensor/index.ts'
import { runAlgorithm, stateFromJson, stateToJson } from '../trace/index.ts'
import {
  adaptDomains,
  type DomainAdaptationOptions,
  type DomainAdaptationState,
  dannSchedule,
  domainAdaptationAlgorithm,
} from './domain-adaptation.ts'

const sourceRows = [
  [-1.2, 0.1],
  [-0.8, -0.2],
  [-1.1, -0.3],
  [-0.9, 0.3],
  [-1.0, 0.0],
  [-1.3, 0.2],
  [1.2, -0.1],
  [0.8, 0.2],
  [1.1, 0.3],
  [0.9, -0.3],
  [1.0, 0.0],
  [1.3, -0.2],
]
const labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
// The target is the source stretched by two and moved by (1.5, 0.5).
const targetRows = toFlat(add(mul(tensor(sourceRows), 2), tensor([1.5, 0.5])))
const target = Array.from({ length: sourceRows.length }, (_, i) => [targetRows[2 * i] ?? 0, targetRows[2 * i + 1] ?? 0])

const modules = () => ({
  extractor: new Linear(2, 2, { key: key(1) }),
  head: new Linear(2, 2, { key: key(2) }),
})
const base = (): Omit<DomainAdaptationOptions, 'method'> => ({
  ...modules(),
  source: { x: sourceRows, y: labels },
  target: { x: target },
  steps: 40,
  optimiser: adam({ learningRate: 0.02 }),
  key: key(0),
})
const flat = (p: Params): number[] => Object.values(p).flatMap((v) => Array.from(toFlat(v as Value)))
const close = (a: readonly number[], b: readonly number[], digits = 12): void => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i] ?? 0, digits)
}

describe('dannSchedule', () => {
  it('starts at zero, follows 2 / (1 + exp(-10 p)) - 1 and tends to one', () => {
    expect(dannSchedule(0)).toBe(0)
    expect(dannSchedule(0.5)).toBeCloseTo(2 / (1 + Math.exp(-5)) - 1, 14)
    expect(dannSchedule(1)).toBeGreaterThan(0.9999)
    expect(dannSchedule(0.2)).toBeLessThan(dannSchedule(0.4))
    expect(dannSchedule(0.5, 1)).toBeCloseTo(2 / (1 + Math.exp(-0.5)) - 1, 14)
  })
})

describe('adaptDomains', () => {
  it('is plain training on the source at method source-only (the same Adam steps, written out)', () => {
    const options = base()
    const result = adaptDomains({ ...options, method: 'source-only' })
    const { extractor, head } = modules()
    const optimiser = adam({ learningRate: 0.02 })
    let params = { extractor: extractor.params, head: head.params }
    let state = optimiser.init(params as never)
    for (let step = 0; step < 40; step++) {
      const { grad } = valueAndGrad((p: typeof params) =>
        crossEntropy(
          head.apply(p.head, extractor.apply(p.extractor, tensor(sourceRows)) as Value) as Value,
          tensor(labels, { dtype: 'int32' }),
        ),
      )(params)
      const u = optimiser.update(grad as never, state as never, params as never)
      state = u.state as never
      params = applyUpdates(params as never, u.updates) as typeof params
    }
    close(flat(result.params.extractor), flat(params.extractor))
    close(flat(result.params.head), flat(params.head))
    expect(result.history).toHaveLength(40)
    expect(result.history[39]?.sourceLoss).toBeLessThan(result.history[0]?.sourceLoss ?? 0)
    expect(Number.isNaN(result.history[0]?.alignment)).toBe(true)
  })

  it('weights the source cross-entropy by the importance weights (their mean is normalised to one)', () => {
    const w = [1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3]
    const r = adaptDomains({ ...base(), method: 'importance', importance: w, steps: 1 })
    const { extractor, head } = modules()
    const logits = head.apply(head.params, extractor.apply(extractor.params, tensor(sourceRows)) as Value) as Value
    const terms = toFlat(crossEntropy(logits, tensor(labels, { dtype: 'int32' }), { reduction: 'none' }))
    // The weights over their mean are 0.5 and 1.5: the loss is the weighted mean of the terms.
    const scaled = w.map((v) => v / 2)
    const want = scaled.reduce((s, v, i) => s + v * (terms[i] ?? 0), 0) / scaled.reduce((s, v) => s + v, 0)
    expect(r.history[0]?.sourceLoss).toBeCloseTo(want, 12)
    // Equal weights are the source-only run.
    const equal = adaptDomains({ ...base(), method: 'importance', importance: Array.from(w, () => 7) })
    const plain = adaptDomains({ ...base(), method: 'source-only' })
    close(flat(equal.params.head), flat(plain.params.head))
  })

  it('finds importance weights from a domain classifier when none are given', () => {
    const r = adaptDomains({ ...base(), method: 'importance', steps: 3 })
    expect(r.history.every((h) => Number.isFinite(h.loss))).toBe(true)
  })

  it('brings the two domains’ features closer with coral and with mmd', () => {
    const distance = (r: ReturnType<typeof adaptDomains>, kind: 'coral' | 'mmd'): number => {
      const zs = r.features(sourceRows)
      const zt = r.features(target)
      return item(kind === 'coral' ? coral(zs, zt) : mmd(zs, zt, { bandwidths: [1] }))
    }
    const baseline = adaptDomains({ ...base(), method: 'source-only', steps: 150 })
    for (const kind of ['coral', 'mmd'] as const) {
      const aligned = adaptDomains({ ...base(), method: kind, weight: 20, steps: 150 })
      expect(distance(aligned, kind)).toBeLessThan(0.5 * distance(baseline, kind))
      expect(aligned.history[0]?.lambda).toBe(20)
      expect(aligned.history[0]?.alignment).toBeGreaterThan(0)
    }
  })

  it('logs the dann reversal factor along the schedule and trains the domain head', () => {
    const r = adaptDomains({ ...base(), method: 'dann', steps: 21 })
    expect(r.history[0]?.lambda).toBe(0)
    expect(r.history[20]?.lambda).toBeCloseTo(dannSchedule(1), 12)
    expect(r.history[10]?.lambda).toBeCloseTo(dannSchedule(0.5), 12)
    expect(r.params.domain).toBeDefined()
    expect(r.history.every((h) => Number.isFinite(h.alignment))).toBe(true)
  })

  it('leaves the extractor to the source loss alone when the reversal factor is zero', () => {
    const dann = adaptDomains({ ...base(), method: 'dann', weight: 0 })
    const plain = adaptDomains({ ...base(), method: 'source-only' })
    close(flat(dann.params.extractor), flat(plain.params.extractor))
    close(flat(dann.params.head), flat(plain.params.head))
    // The domain head still learned: it is not at its starting point.
    expect(dann.history[39]?.alignment).toBeLessThan(dann.history[0]?.alignment ?? 0)
  })

  it('moves the extractor of dann away from the source-only path when the reversal is on', () => {
    const dann = adaptDomains({ ...base(), method: 'dann', weight: 1 })
    const plain = adaptDomains({ ...base(), method: 'source-only' })
    const a = flat(dann.params.extractor)
    const b = flat(plain.params.extractor)
    expect(Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? 0))))).toBeGreaterThan(1e-4)
  })

  it('weights source classes by the target’s predicted proportions (partial adaptation)', () => {
    // A target with class 0 inputs only: after the head has learned the source, class 1 gets a small weight.
    const onlyZero = sourceRows.slice(0, 6).map(([a = 0, b = 0]) => [a * 1.2, b])
    const r = adaptDomains({
      ...base(),
      target: { x: onlyZero },
      method: 'coral',
      classWeighting: 20,
      steps: 100,
      optimiser: adam({ learningRate: 0.05 }),
    })
    expect(r.classWeights).toHaveLength(2)
    expect(Math.max(...r.classWeights)).toBe(1)
    expect(r.classWeights[0]).toBe(1)
    expect(r.classWeights[1]).toBeLessThan(0.3)
    const without = adaptDomains({ ...base(), method: 'coral', steps: 5 })
    expect(without.classWeights).toEqual([1, 1])
  })

  it('draws the alignment minibatches from the key: the same key repeats, another differs', () => {
    const run = (k: number): number[] =>
      flat(adaptDomains({ ...base(), method: 'coral', batchSize: 3, key: key(k), steps: 10 }).params.head)
    close(run(0), run(0))
    expect(Math.max(...run(0).map((v, i) => Math.abs(v - (run(1)[i] ?? 0))))).toBeGreaterThan(1e-9)
  })

  it('runs as an algorithm whose state survives serialisation, and logs the method name', () => {
    const algorithm = domainAdaptationAlgorithm({ ...base(), method: 'coral', steps: 4 })
    expect(algorithm.name).toBe('domain-adaptation-coral')
    const { state, status } = runAlgorithm(algorithm, { maxSteps: 4, key: key(0) })
    expect(status).toBe('completed')
    const again = stateFromJson(stateToJson(state)) as DomainAdaptationState
    expect(again.step).toBe(4)
    close(flat(again.params.head), flat(state.params.head))
  })

  it('refuses no steps, labels of the wrong length, and importance weights of the wrong length', () => {
    expect(() => adaptDomains({ ...base(), method: 'coral', steps: 0 })).toThrow(/at least one step/)
    expect(() => adaptDomains({ ...base(), method: 'coral', source: { x: sourceRows, y: [0, 1] } })).toThrow(
      /2 labels for 12/,
    )
    expect(() => adaptDomains({ ...base(), method: 'importance', importance: [1, 2] })).toThrow(
      /2 importance weights for 12/,
    )
  })
})
