import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { blobs, digits } from '../datasets/index.ts'
import { key, uniform } from '../random/index.ts'
import { add, asTensor, concat, mod, mul, sliceAxis, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { conditionalVariationalAutoencoder } from './conditional-vae.ts'
import { kNeighboursClassifier } from './neighbours.ts'

const last = (values: { readonly values: unknown }): number => Array.from(toFlat(values.values as Tensor)).at(-1) ?? NaN
/** The shape of the tensor recorded at each step of a channel. */
const shapeOf = (steps: { readonly values: unknown }): readonly number[] => (steps.values as Tensor[])[0]?.shape ?? []
const first = (values: { readonly values: unknown }): number => Array.from(toFlat(values.values as Tensor))[0] ?? NaN

/** Three Gaussian classes of unit spread at known centres on a regular polygon, six spreads apart. */
const classes = generate(blobs, {
  key: key(1),
  knobs: { n: 600, nFeatures: 2, centers: 3, layout: 'polygon', separation: 6, clusterStd: 1 },
})
const centres = classes.truth.latents?.['centers'] as number[][]
const { x, y } = classes.data
const spread = { latent: 2, hidden: [32], epochs: 60, batchSize: 50, learningRate: 0.01, outputNoise: 0.5 }
/** The same labels moved to other rows: what a model that is told nothing true about the rows has to make do with. */
const shuffled = Array.from(toFlat(y)).map((_, i, all) => all[(i * 7 + 3) % all.length] as number)

const meanOf = (rows: Tensor): number[] => {
  const f = Array.from(toFlat(rows))
  const m = rows.shape[0] ?? 1
  return [0, 1].map((j) => f.filter((_, i) => i % 2 === j).reduce((a, b) => a + b, 0) / m)
}

describe('conditionalVariationalAutoencoder on classes with known centres', () => {
  const watch = { 'cvae/accuracy': true, 'cvae/conditionEffect': true, 'cvae/classAccuracy': true } as const
  const model = conditionalVariationalAutoencoder(spread).withObservables({ fit: watch }).fit({ x, y })
  const blind = conditionalVariationalAutoencoder(spread).withObservables({ fit: watch }).fit({ x, y: shuffled })
  const judge = kNeighboursClassifier().fit({ x, y })

  it('draws rows around the centre of the class it is asked for', () => {
    for (const [c, centre] of centres.entries()) {
      const got = meanOf(model.sample(400, { condition: c }))
      expect(
        Math.hypot((got[0] as number) - (centre[0] as number), (got[1] as number) - (centre[1] as number)),
      ).toBeLessThan(0.3)
    }
  })

  it('is believed by a classifier of the real rows, and a model told nothing true is not', () => {
    const real = model.sampleAccuracy((rows) => judge.predict(rows), { perCondition: 100 })
    const noise = blind.sampleAccuracy((rows) => judge.predict(rows), { perCondition: 100 })
    expect(real.accuracy).toBeGreaterThan(0.97)
    expect(Array.from(toFlat(real.perCondition)).every((a) => a > 0.9)).toBe(true)
    // With labels moved to other rows the condition says nothing: samples land in the three classes about equally.
    expect(noise.accuracy).toBeLessThan(0.5)
  })

  it('shows the class accuracy and the effect of the condition while it trains', () => {
    expect(last(model.observed['cvae/accuracy'])).toBeGreaterThan(0.97)
    expect(shapeOf(model.observed['cvae/classAccuracy'])).toEqual([3])
    expect(first(model.observed['cvae/accuracy'])).toBeLessThan(last(model.observed['cvae/accuracy']))
    // The decoder of the model that was told the truth moves its rows with the condition; the other one ignores it.
    expect(last(model.observed['cvae/conditionEffect'])).toBeGreaterThan(5)
    expect(last(blind.observed['cvae/conditionEffect'])).toBeLessThan(0.5)
  })
})

describe('conditionalVariationalAutoencoder on digits', () => {
  const data = digits()
  const images = mul(sliceAxis(asTensor(data.x), 0, 0, 900), 1 / 16) as Tensor
  const labels = sliceAxis(asTensor(data.y), 0, 0, 900) as Tensor
  const held = mul(sliceAxis(asTensor(data.x), 0, 900, 1500), 1 / 16) as Tensor
  const heldLabels = sliceAxis(asTensor(data.y), 0, 900, 1500) as Tensor
  const settings = { latent: 8, hidden: [64], epochs: 80, batchSize: 50, learningRate: 0.003, outputNoise: 0.25 }
  const judge = kNeighboursClassifier().fit({ x: images, y: labels })
  const model = conditionalVariationalAutoencoder(settings).fit({ x: images, y: labels })
  const blind = conditionalVariationalAutoencoder(settings).fit({
    x: images,
    y: Array.from(toFlat(labels)).map((_, i, all) => all[(i * 7 + 3) % all.length] as number),
  })

  it('writes digits of the class it is asked for, which a classifier of real digits reads as that class', () => {
    // The classifier reads real held-out digits right 96 times in 100; chance for ten classes is 10 in 100.
    const real = toFlat(judge.predict(held)).filter((v, i) => v === toFlat(heldLabels)[i]).length / 600
    expect(real).toBeGreaterThan(0.93)
    const made = model.sampleAccuracy((rows) => judge.predict(rows), { perCondition: 50 })
    const none = blind.sampleAccuracy((rows) => judge.predict(rows), { perCondition: 50 })
    expect(made.accuracy).toBeGreaterThan(0.9)
    expect(Math.min(...toFlat(made.perCondition))).toBeGreaterThan(0.75)
    expect(none.accuracy).toBeLessThan(0.25)
    expect(made.accuracy).toBeGreaterThan(none.accuracy + 0.6)
  })

  it('rebuilds held-out digits under their own class better than under another one', () => {
    const mean = (t: Tensor): number => toFlat(t).reduce((a, b) => a + b, 0) / (t.shape[0] ?? 1)
    const next = mod(add(heldLabels, 1), 10) as Tensor
    expect(mean(model.anomalyScore(held, heldLabels))).toBeLessThan(mean(model.anomalyScore(held, next)))
    expect(model.anomalyScore(held, next).shape).toEqual([600])
  })
})

describe('conditionalVariationalAutoencoder on a condition that is a number', () => {
  // x = (c, 2c, -c) plus a little noise, for a condition c in [0, 1]: the row at c = 0.8 is known.
  const c = uniform(key(5), [400, 1])
  const rows = add(
    mul(concat([c, mul(c, 2), mul(c, -1)], 1), 1),
    mul(uniform(key(6), [400, 3], { low: -0.05, high: 0.05 }), 1),
  ) as Tensor
  const model = conditionalVariationalAutoencoder({
    latent: 2,
    hidden: [32],
    epochs: 80,
    batchSize: 50,
    learningRate: 0.01,
    outputNoise: 0.1,
  }).fit({
    x: rows,
    y: c,
  })

  it('draws rows at the value of the condition it is asked for', () => {
    const got = toFlat(model.sample(300, { condition: [[0.8]] }))
    const at = (j: number): number => got.filter((_, i) => i % 3 === j).reduce((a, b) => a + b, 0) / 300
    expect(Math.abs(at(0) - 0.8)).toBeLessThan(0.1)
    expect(Math.abs(at(1) - 1.6)).toBeLessThan(0.15)
    expect(Math.abs(at(2) + 0.8)).toBeLessThan(0.1)
  })

  it('has the channels of classes empty, and reads a matrix condition', () => {
    const watched = conditionalVariationalAutoencoder({ ...{ latent: 2, hidden: [8], epochs: 2 } })
      .withObservables({ fit: { 'cvae/classAccuracy': true, 'cvae/accuracy': true } })
      .fit({ x: rows, y: c })
    // A condition of 400 distinct values is not a set of classes to score samples against.
    expect(shapeOf(watched.observed['cvae/classAccuracy'])).toEqual([0])
    expect(Number.isNaN(last(watched.observed['cvae/accuracy']))).toBe(true)
  })
})

describe('conditionalVariationalAutoencoder verbs and channels', () => {
  const settings = { ...spread, epochs: 4 }
  const plain = conditionalVariationalAutoencoder(settings).fit({ x, y })
  const seen = conditionalVariationalAutoencoder(settings).withObservables({ fit: 'all', predict: 'all' }).fit({ x, y })

  it('records everything it can without changing a parameter', () => {
    expect(seen.params).toEqual(plain.params)
    expect(shapeOf(seen.observed['cvae/latent'])).toEqual([256, 2])
    expect(shapeOf(seen.observed['cvae/klPerUnit'])).toEqual([2])
    expect(Number.isFinite(last(seen.observed['cvae/reconstruction']))).toBe(true)
    expect(Number.isFinite(last(seen.observed['cvae/kl']))).toBe(true)
  })

  it('reads rows under a condition given beside them or already appended', () => {
    const joined = seen.withCondition(x, y)
    expect(joined.shape).toEqual([600, 5])
    expect(toArray(seen.predict(x, y))).toEqual(toArray(seen.predict(joined)))
    expect(toArray(seen.transform(x, y))).toEqual(toArray(seen.transform(joined)))
    expect(seen.transform(x, y).shape).toEqual([600, 2])
    expect(toArray(seen.inverseTransform(seen.transform(x, y), y))).toEqual(toArray(seen.predict(x, y)))
    expect(seen.anomalyScore(x, y).shape).toEqual([600])
    expect(seen.score({ x, y })).toBeLessThan(0)
    expect(() => seen.predict(x)).toThrow(/condition/)
  })

  it('answers a query with the posterior and the error under the condition the rows carry', () => {
    const query = seen.query(seen.withCondition(x, y))
    expect(toArray(query.observed['query/mean'])).toEqual(toArray(seen.transform(x, y)))
    expect(query.observed['query/logVariance'].shape).toEqual([600, 2])
    expect(toArray(query.observed['query/error'])).toEqual(toArray(seen.anomalyScore(x, y)))
  })

  it('samples repeatably, cycles the classes by default, and comes back from its parameters', () => {
    expect(toArray(seen.sample(5, { condition: 1, key: key(3) }))).toEqual(
      toArray(seen.sample(5, { condition: 1, key: key(3) })),
    )
    expect(toArray(seen.sample(6, { key: key(3) }))).toEqual(
      toArray(seen.sample(6, { condition: [0, 1, 2, 0, 1, 2], key: key(3) })),
    )
    const again = conditionalVariationalAutoencoder(settings).revive(seen.params)
    expect(toArray(again.predict(x, y))).toEqual(toArray(seen.predict(x, y)))
    expect(toArray(again.sample(4, { condition: 2, key: key(9) }))).toEqual(
      toArray(seen.sample(4, { condition: 2, key: key(9) })),
    )
  })

  it('is a session that can be stepped, and the model at a step samples', () => {
    const session = conditionalVariationalAutoencoder({ ...settings, epochs: 3 })
      .withObservables({ fit: { 'cvae/accuracy': true } })
      .session({ x, y }, { key: key(0), mode: 'live' })
    session.advance({ steps: 2 })
    expect(session.t).toBe(2)
    expect(session.fittedAt(2).sample(3, { condition: 0 }).shape).toEqual([3, 2])
  })

  it('refuses what it cannot condition on', () => {
    expect(() => conditionalVariationalAutoencoder(settings).fit({ x })).toThrow(/needs y/)
    expect(() => conditionalVariationalAutoencoder(settings).fit({ x, y: [0.5, 1, 2] })).toThrow(/whole numbers/)
    expect(() => conditionalVariationalAutoencoder({ latent: 0 }).fit({ x, y })).toThrow(/latent/)
    expect(() => seen.sample(2, { condition: 7 })).toThrow(/outside/)
    expect(() => seen.sample(2, { condition: [[1, 2]] })).toThrow(/columns/)
  })
})
