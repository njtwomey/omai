import { describe, expect, it } from 'vitest'
import { xy } from '../data/index.ts'
import { digits } from '../datasets/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { fit, Linear } from '../nn/index.ts'
import { sgd } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { asTensor, mul, sliceAxis, type Tensor, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { federatedAveragingAlgorithm, federatedClassifier, splitClients } from './federated.ts'

const images = digits()
const x = mul(asTensor(images.x), 1 / 16) as Tensor
const y = asTensor(images.y)
const rows = (from: number, to: number) => ({
  x: sliceAxis(x, 0, from, to) as Tensor,
  y: sliceAxis(y, 0, from, to) as Tensor,
})
const train = rows(0, 800)
const test = rows(800, 1300)

/** How many rows of each class each client has. */
const table = (labels: Tensor, of: Tensor, clients: number): number[][] => {
  const c = Array.from(toFlat(of))
  const k = Array.from(toFlat(labels))
  return Array.from({ length: clients }, (_, client) =>
    Array.from({ length: 10 }, (_, cls) => c.filter((v, i) => v === client && k[i] === cls).length),
  )
}

describe('splitClients', () => {
  const held = (split: 'uniform' | 'shards' | 'dirichlet', alpha = 0.5) =>
    table(train.y, splitClients(train.y, 5, { split, alpha, key: key(1) }), 5)
  const classesOf = (t: number[][]): number[] => t.map((r) => r.filter((v) => v > 0).length)

  it('deals equal parts evenly', () => {
    const t = held('uniform')
    expect(t.map((r) => r.reduce((a, b) => a + b, 0))).toEqual([160, 160, 160, 160, 160])
    expect(classesOf(t)).toEqual([10, 10, 10, 10, 10])
  })

  it('gives each client a few classes by shards', () => {
    const t = held('shards')
    expect(t.map((r) => r.reduce((a, b) => a + b, 0))).toEqual([160, 160, 160, 160, 160])
    for (const seen of classesOf(t)) expect(seen).toBeLessThanOrEqual(4)
  })

  it('skews by the Dirichlet concentration', () => {
    const largest = (t: number[][]): number =>
      Math.max(...Array.from({ length: 10 }, (_, c) => Math.max(...t.map((r) => r[c] ?? 0))))
    expect(largest(held('dirichlet', 0.05))).toBeGreaterThan(60)
    expect(largest(held('dirichlet', 1000))).toBeLessThan(25)
    expect(
      held('dirichlet')
        .flat()
        .reduce((a, b) => a + b, 0),
    ).toBe(800)
  })

  it('refuses more clients than rows', () => {
    expect(() => splitClients([0, 1], 3)).toThrow(/clients/)
  })
})

describe('federatedAveragingAlgorithm', () => {
  it('is plain gradient descent with one client', () => {
    const data = xy(train.x, train.y)
    const model = new Linear(64, 10, { key: key(2) })
    const start = model.params
    const state = runAlgorithm(
      federatedAveragingAlgorithm({
        model,
        start,
        clients: [data],
        classes: 10,
        optimiser: () => sgd({ learningRate: 0.5 }),
        localSteps: 5,
        mu: 0,
      }),
      { maxSteps: 4 },
    ).state
    const plain = new Linear(64, 10, { key: key(2) })
    fit(plain, data, { loss: crossEntropy, optimizer: sgd({ learningRate: 0.5 }), epochs: 20 })
    for (const name of ['weight', 'bias']) {
      const got = Array.from(toFlat(state.params[name] as Tensor))
      const want = Array.from(toFlat(plain.params[name] as Tensor))
      for (const [i, v] of got.entries()) expect(v).toBeCloseTo(want[i] ?? 0, 10)
    }
    // Averaging one client is its weights again, to rounding.
    expect(toFlat(state.drift)[0]).toBeCloseTo(0, 12)
  })
})

describe('federatedClassifier', () => {
  const watched = (split: 'uniform' | 'shards', mu = 0) =>
    federatedClassifier({ split, mu })
      .withObservables({ fit: { 'fed/drift': true, 'fed/accuracy': true, 'fed/localAccuracy': true } })
      .fit(train)
  const even = watched('uniform')
  const skewed = watched('shards')
  const held = watched('shards', 0.3)
  const last = (values: unknown): number[] => Array.from(toFlat((values as readonly Tensor[]).at(-1) as Tensor))
  const meanOf = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length

  it('learns the digits from evenly dealt clients', () => {
    expect(even.score(test)).toBeGreaterThan(0.92)
  })

  it('drifts apart when the clients hold different classes, and each alone is poor', () => {
    expect(meanOf(last(skewed.observed['fed/drift'].values))).toBeGreaterThan(
      3 * meanOf(last(even.observed['fed/drift'].values)),
    )
    for (const a of last(skewed.observed['fed/localAccuracy'].values)) expect(a).toBeLessThan(0.75)
    // The average is far better than any one of them.
    expect(skewed.score(test)).toBeGreaterThan(0.88)
    expect(skewed.score(test)).toBeLessThan(even.score(test))
  })

  it('keeps the clients nearer with a proximal term', () => {
    expect(meanOf(last(held.observed['fed/drift'].values))).toBeLessThan(
      0.9 * meanOf(last(skewed.observed['fed/drift'].values)),
    )
  })

  it('says what each client held, and comes back from its parameters', () => {
    expect(even.clientCounts.shape).toEqual([5, 10])
    expect(Array.from(toFlat(even.clientCounts)).reduce((a, b) => a + b, 0)).toBe(800)
    const again = federatedClassifier({ split: 'uniform' }).revive(even.params)
    expect(Array.from(toFlat(again.predict(test.x)))).toEqual(Array.from(toFlat(even.predict(test.x))))
    expect(even.predictProba(test.x).shape).toEqual([500, 10])
  })

  it('records the logits of a query and changes nothing by recording', () => {
    const settings = { rounds: 2, localSteps: 2 }
    const plain = federatedClassifier(settings).fit(train)
    const seen = federatedClassifier(settings).withObservables({ fit: 'all', predict: 'all' }).fit(train)
    expect(seen.params).toEqual(plain.params)
    expect(seen.query(test.x).observed['query/logits'].shape).toEqual([500, 10])
  })

  it('refuses settings it cannot use', () => {
    expect(() => federatedClassifier().fit({ x: train.x, y: asTensor(toFlat(train.y).map(() => 1)) })).toThrow(
      /two classes/,
    )
  })
})
