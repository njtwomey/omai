import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { add, concat, mul, type Tensor, take, tensor, toFlat } from '../tensor/index.ts'
import { metricEncoder, retrievalRecall } from './metric-encoder.ts'

/**
 * Ten classes of 40 rows: 4 columns that carry the class (its centre plus a little noise) and 12 of loud noise. The
 * first six classes train, the last four are held out.
 */
function planted() {
  const centres = mul(normal(key(10), [10, 4]), 2) as Tensor
  const labels = Array.from({ length: 400 }, (_, i) => i % 10)
  const informative = add(
    take(centres, tensor(labels, { dtype: 'int32' }), 0),
    mul(normal(key(11), [400, 4]), 0.6),
  ) as Tensor
  const x = concat([informative, mul(normal(key(12), [400, 12]), 2)], 1) as Tensor
  const rows = (keep: (c: number) => boolean) => {
    const chosen = labels.flatMap((c, i) => (keep(c) ? [i] : []))
    return { x: take(x, tensor(chosen, { dtype: 'int32' }), 0) as Tensor, y: chosen.map((i) => labels[i] as number) }
  }
  return { train: rows((c) => c < 6), test: rows((c) => c >= 6) }
}

const WATCHED = {
  'metric/loss': true,
  'metric/active': true,
  'metric/recall1': true,
  'metric/spread': true,
  'metric/positiveDistance': true,
  'metric/negativeDistance': true,
  'metric/proxies': true,
} as const

type Stepped<T> = { readonly steps: Tensor; readonly values: T }

const series = (channel: unknown): number[] => Array.from(toFlat((channel as Stepped<Tensor>).values), Number)

/** How many steps a channel was written at. */
const written = (channel: unknown): number => (channel as Stepped<unknown>).steps.shape[0] as number

describe('metricEncoder', () => {
  const { train, test } = planted()
  const raw = retrievalRecall(test.x, test.y)

  it.each(['semiHard', 'supervisedContrastive'])('raises recall on classes it never saw: %s', (kind) => {
    const fitted = metricEncoder({ loss: { kind }, steps: 150 }).fit(train, { key: key(1) })
    expect(raw).toBeLessThan(0.75)
    expect(fitted.recall(test)).toBeGreaterThan(raw + 0.1)
  })

  it('shows the loss, the distances, the spread and the recall while it trains', () => {
    const run = metricEncoder({ steps: 100 })
      .withObservables({ fit: WATCHED })
      .fit(train, { key: key(1) })
    const seen = run.observed
    const [loss, active] = [series(seen['metric/loss']), series(seen['metric/active'])]
    expect(loss).toHaveLength(100)
    expect(loss.at(-1)).toBeLessThan(loss[0] as number)
    expect(active.at(-1)).toBeLessThan(active[0] as number)
    expect(series(seen['metric/recall1']).at(-1)).toBeGreaterThan(0.95)
    const near = series(seen['metric/positiveDistance']).at(-1) as number
    expect(series(seen['metric/negativeDistance']).at(-1)).toBeGreaterThan(1.5 * near)
    // Not collapsed: unit codes far from their mean.
    expect(series(seen['metric/spread']).at(-1)).toBeGreaterThan(0.5)
    // A triplet loss has no class vectors to show.
    expect(written(seen['metric/proxies'])).toBe(0)
  })

  it('learns one vector per training class under a proxy loss', () => {
    const run = metricEncoder({ loss: { kind: 'proxyAnchor' }, steps: 150 })
      .withObservables({ fit: { 'metric/proxies': true, 'metric/active': true } })
      .fit(train, { key: key(1) })
    const proxies = run.observed['metric/proxies'] as unknown as Stepped<Tensor[]>
    expect(proxies.values).toHaveLength(150)
    expect(proxies.values.at(-1)?.shape).toEqual([6, 16])
    expect(written(run.observed['metric/active'])).toBe(0)
    expect(run.recall(test)).toBeGreaterThan(raw + 0.1)
  })

  it('transforms to unit codes and retrieves the nearest rows of a gallery', () => {
    const fitted = metricEncoder({ code: 3, steps: 30 }).fit(train, { key: key(2) })
    const codes = fitted.transform(train.x)
    expect(codes.shape).toEqual([240, 3])
    expect(Math.hypot(...Array.from(toFlat(codes)).slice(0, 3).map(Number))).toBeCloseTo(1, 12)
    // Each row of the gallery is the nearest to itself.
    const nearest = Array.from(toFlat(fitted.retrieve(train.x, train.x, 1)), Number)
    expect(nearest.slice(0, 20)).toEqual(Array.from({ length: 20 }, (_, i) => i))
  })

  it('refuses data with a single class and labels of the wrong length', () => {
    const x = [[0], [1], [2]]
    expect(() => metricEncoder().fit({ x, y: [0, 0, 0] })).toThrow(/two classes/)
    expect(() => metricEncoder().fit({ x, y: [0, 1] })).toThrow(/label/)
  })
})

describe('retrievalRecall', () => {
  it('counts the rows that find their own class among the k nearest others', () => {
    const z = [[0], [1], [2.5], [4.5], [7]]
    const y = [0, 0, 1, 0, 1]
    expect(retrievalRecall(z, y)).toBe(2 / 5)
    expect(retrievalRecall(z, y, 2)).toBe(3 / 5)
    expect(retrievalRecall(z, y, 3)).toBe(4 / 5)
    expect(retrievalRecall(z, y, 4)).toBe(1)
  })
})
