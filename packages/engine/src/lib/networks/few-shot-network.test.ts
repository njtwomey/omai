import { describe, expect, it } from 'vitest'
import { fewShotEpisode } from '../datasets/index.ts'
import { scoreEpisode } from '../learn/prototype-classifier.ts'
import { foldIn, key, normal } from '../random/index.ts'
import { add, concat, mul, type Tensor, take, tensor, toFlat } from '../tensor/index.ts'
import { fewShotNetwork } from './few-shot-network.ts'

/**
 * Thirty classes of 30 rows: 4 columns that carry the class and 12 of loud noise. The first twenty classes train, the
 * last ten are held out, so that 5-way episodes of them are of classes never seen.
 */
function planted() {
  const centres = mul(normal(key(10), [30, 4]), 2) as Tensor
  const labels = Array.from({ length: 900 }, (_, i) => i % 30)
  const at = tensor(labels, { dtype: 'int32' })
  const informative = add(take(centres, at, 0), mul(normal(key(11), [900, 4]), 0.6)) as Tensor
  const x = concat([informative, mul(normal(key(12), [900, 12]), 2)], 1) as Tensor
  const rows = (keep: (c: number) => boolean) => {
    const chosen = labels.flatMap((c, i) => (keep(c) ? [i] : []))
    return { x: take(x, tensor(chosen, { dtype: 'int32' }), 0) as Tensor, y: chosen.map((i) => labels[i] as number) }
  }
  return { train: rows((c) => c < 20), test: rows((c) => c >= 20) }
}

type Stepped<T> = { readonly steps: Tensor; readonly values: T }
const series = (channel: unknown): number[] => Array.from(toFlat((channel as Stepped<Tensor>).values), Number)
const last = (channel: unknown): Tensor => (channel as Stepped<Tensor[]>).values.at(-1) as Tensor

const WATCHED = {
  'fewshot/loss': true,
  'fewshot/accuracy': true,
  'fewshot/spread': true,
  'fewshot/classes': true,
  'fewshot/probabilities': true,
  'fewshot/prototypes': true,
  'fewshot/attention': true,
} as const

describe('fewShotNetwork', () => {
  const { train, test } = planted()
  // The raw rows read the same way: class means of the support, on 100 episodes of the held-out classes.
  const rawAccuracy = (): number => {
    const episodes = Array.from({ length: 100 }, (_, i) =>
      fewShotEpisode(test, { ways: 5, shots: 5, queries: 5, key: foldIn(key(0), i) }),
    )
    return episodes.reduce((total, e) => total + scoreEpisode(e).accuracy, 0) / episodes.length
  }

  it.each(['prototypical', 'matching'])('places rows of unseen classes from five examples each: %s', (kind) => {
    const fitted = fewShotNetwork({ method: { kind }, steps: 120 }).fit(train, { key: key(1) })
    const result = fitted.evaluate(test, { queries: 5, episodes: 100 })
    expect([result.ways, result.shots, result.accuracies.shape[0]]).toEqual([5, 5, 100])
    // The raw rows reach about 0.65 and the four informative columns alone about 0.96.
    expect(result.accuracy).toBeGreaterThan(0.75)
    expect(result.standardError).toBeLessThan(0.02)
    expect(rawAccuracy()).toBeLessThan(0.7)
  })

  it('shows each episode: its classes, its accuracy and the class means or the attention', () => {
    const run = fewShotNetwork({ steps: 60, shots: 2, queries: 3 })
      .withObservables({ fit: WATCHED })
      .fit(train, { key: key(1) })
    const seen = run.observed
    const [loss, accuracy] = [series(seen['fewshot/loss']), series(seen['fewshot/accuracy'])]
    expect(loss).toHaveLength(60)
    expect(loss.at(-1)).toBeLessThan(0.3 * (loss[0] as number))
    expect(accuracy.at(-1)).toBeGreaterThan(0.85)
    expect(series(seen['fewshot/spread']).at(-1)).toBeGreaterThan(0.5)
    const classes = Array.from(toFlat(last(seen['fewshot/classes'])), Number)
    expect(new Set(classes).size).toBe(5)
    expect(classes.every((c) => c >= 0 && c < 20)).toBe(true)
    expect(last(seen['fewshot/probabilities']).shape).toEqual([15, 5])
    expect(last(seen['fewshot/prototypes']).shape).toEqual([5, 16])
    expect((seen['fewshot/attention'] as unknown as Stepped<Tensor[]>).values).toHaveLength(0)
    const matching = fewShotNetwork({ method: { kind: 'matching' }, steps: 2, shots: 2, queries: 3 })
      .withObservables({ fit: WATCHED })
      .fit(train, { key: key(1) })
    expect(last(matching.observed['fewshot/attention']).shape).toEqual([15, 10])
    expect((matching.observed['fewshot/prototypes'] as unknown as Stepped<Tensor[]>).values).toHaveLength(0)
  })

  it('classifies by the support it is given, in any order, under the labels of the support', () => {
    const fitted = fewShotNetwork({ steps: 40, shots: 2, queries: 3 }).fit(train, { key: key(2) })
    const rows = tensor([0, 10, 1, 11], { dtype: 'int32' })
    // Rows 0 and 10 are of the first held-out class, rows 1 and 11 of the second.
    const support = { x: take(test.x, rows, 0) as Tensor, y: [7, 7, 3, 3] }
    const swapped = { x: take(test.x, tensor([1, 0, 11, 10], { dtype: 'int32' }), 0) as Tensor, y: [3, 7, 3, 7] }
    const queries = take(test.x, tensor([20, 21, 30], { dtype: 'int32' }), 0) as Tensor
    const labels = Array.from(toFlat(fitted.classify(support, queries)), Number)
    expect(Array.from(toFlat(fitted.classify(swapped, queries)), Number)).toEqual(labels)
    expect(labels.every((c) => c === 3 || c === 7)).toBe(true)
    const proba = Array.from(toFlat(fitted.classProbabilities(support, queries)), Number)
    expect((proba[0] as number) + (proba[1] as number)).toBeCloseTo(1, 12)
    // The first column of the probabilities is the smaller label, 3.
    expect(labels[0]).toBe((proba[0] as number) > 0.5 ? 3 : 7)
  })

  it('agrees with scoreEpisode on one episode of its codes', () => {
    const fitted = fewShotNetwork({ steps: 20, shots: 2, queries: 3 }).fit(train, { key: key(3) })
    const support = tensor([0, 10, 1, 11], { dtype: 'int32' })
    const query = tensor([20, 21, 30, 31], { dtype: 'int32' })
    const episode = {
      support: { x: take(test.x, support, 0) as Tensor, y: [0, 0, 1, 1] },
      query: { x: take(test.x, query, 0) as Tensor, y: [0, 1, 0, 1] },
    }
    const scored = scoreEpisode(episode, { embed: fitted.transform })
    expect(toFlat(fitted.classify(episode.support, episode.query.x))).toEqual(toFlat(scored.predictions))
  })

  it('refuses one class', () => {
    expect(() => fewShotNetwork().fit({ x: [[0], [1]], y: [0, 0] })).toThrow(/two classes/)
  })
})
