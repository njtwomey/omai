import { describe, expect, it } from 'vitest'
import { digits } from '../datasets/index.ts'
import { Linear } from '../nn/index.ts'
import { key, normal } from '../random/index.ts'
import { asTensor, mul, softmax, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { continualClassifier, fisherDiagonal, forgetting } from './continual.ts'

const images = digits()
const data = { x: mul(asTensor(images.x), 1 / 16) as Tensor, y: asTensor(images.y) }

describe('fisherDiagonal', () => {
  it('is the closed form of multinomial logistic regression', () => {
    const model = new Linear(3, 4, { key: key(0) })
    const x = normal(key(1), [20, 3])
    const fisher = fisherDiagonal(model, model.params, x)
    const p = toArray(softmax(model.apply(model.params, x) as Tensor, 1)) as number[][]
    const rows = toArray(x) as number[][]
    const weight = toArray(fisher['weight'] as Tensor) as number[][]
    const bias = Array.from(toFlat(fisher['bias'] as Tensor))
    for (let c = 0; c < 4; c++) {
      const spread = p.map((row) => (row[c] ?? 0) * (1 - (row[c] ?? 0)))
      expect(bias[c]).toBeCloseTo(spread.reduce((a, b) => a + b, 0) / 20, 12)
      for (let j = 0; j < 3; j++)
        expect(weight[c]?.[j]).toBeCloseTo(spread.reduce((a, v, i) => a + v * (rows[i]?.[j] ?? 0) ** 2, 0) / 20, 12)
    }
  })
})

describe('forgetting', () => {
  it('is what the earlier tasks have lost from their best since they were learnt', () => {
    expect(forgetting([[0.9, 0.95, 0.1]])).toBe(0)
    // The 0.95 of the second task before it was learnt does not count.
    expect(
      forgetting([
        [0.9, 0.95, 0.1],
        [0.7, 0.8, 0.1],
        [0.6, 0.75, 0.9],
      ]),
    ).toBeCloseTo((0.3 + 0.05) / 2, 12)
  })
})

describe('continualClassifier', () => {
  const run = (strategy: 'plain' | 'rehearsal' | 'ewc', shift: 'permuted' | 'classes' = 'permuted') =>
    continualClassifier({ strategy, shift, tasks: shift === 'classes' ? 5 : 4 })
      .withObservables({ fit: { 'cl/average': true, 'cl/forgetting': true, 'cl/accuracy': true } })
      .fit(data)
  const plain = run('plain')
  const rehearsal = run('rehearsal')
  const ewc = run('ewc')

  it('forgets the earlier tasks in plain training, less with elastic weights and less still with rehearsal', () => {
    expect(plain.forgetting).toBeGreaterThan(0.35)
    expect(ewc.forgetting).toBeLessThan(plain.forgetting - 0.15)
    expect(rehearsal.forgetting).toBeLessThan(ewc.forgetting - 0.02)
    const average = (m: typeof plain): number => Array.from(toFlat(m.observed['cl/average'].values)).at(-1) ?? 0
    expect(average(ewc)).toBeGreaterThan(average(plain) + 0.1)
    expect(average(rehearsal)).toBeGreaterThan(average(ewc) + 0.05)
  })

  it('learns each task when it comes', () => {
    for (const fitted of [plain, rehearsal, ewc]) {
      const table = toArray(fitted.taskAccuracy) as number[][]
      expect(table[0]?.[0]).toBeGreaterThan(0.9)
      expect(table[3]?.[3]).toBeGreaterThan(0.75)
    }
    expect(Array.from(toFlat(plain.observed['cl/forgetting'].values)).at(-1)).toBe(plain.forgetting)
    expect(plain.observed['cl/accuracy'].values).toHaveLength(4)
  })

  it('cannot keep classes apart that it never saw together by holding weights, only by replaying them', () => {
    const held = run('ewc', 'classes')
    const replayed = run('rehearsal', 'classes')
    expect(held.forgetting).toBeGreaterThan(0.9)
    expect(replayed.forgetting).toBeLessThan(0.2)
    expect(replayed.score(data)).toBeGreaterThan(0.85)
  })

  it('records each task while it is learnt, changes nothing by recording and comes back from its parameters', () => {
    const settings = { tasks: 2, steps: 20, every: 10 }
    const quiet = continualClassifier(settings).fit(data)
    const seen = continualClassifier(settings).withObservables({ fit: 'all', predict: 'all' }).fit(data)
    expect(seen.params).toEqual(quiet.params)
    // Readings at the start, after 10 steps and after 20, of both tasks, for each of the two tasks.
    const curves = seen.observed['cl/curve'].values as unknown as readonly Tensor[]
    expect(curves.map((c) => c.shape)).toEqual([
      [3, 2],
      [3, 2],
    ])
    expect(seen.query(data.x).observed['query/logits'].shape).toEqual([1797, 10])
    const again = continualClassifier(settings).revive(seen.params)
    expect(toArray(again.predict(data.x))).toEqual(toArray(seen.predict(data.x)))
    expect(again.forgetting).toBe(seen.forgetting)
  })

  it('refuses settings it cannot use', () => {
    expect(() => continualClassifier({ shift: 'classes', tasks: 11 }).fit(data)).toThrow(/classes/)
    expect(() => continualClassifier({ tasks: 0 }).fit(data)).toThrow(/tasks/)
  })
})
