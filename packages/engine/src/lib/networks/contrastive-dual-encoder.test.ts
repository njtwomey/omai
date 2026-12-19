import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { generate } from '../data/index.ts'
import { twoViews } from '../datasets/index.ts'
import { key, normal } from '../random/index.ts'
import { concat, cos, mul, sin, sliceAxis, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { contrastiveDualEncoder, contrastiveDualEncoderAlgorithm } from './contrastive-dual-encoder.ts'

// Two views of one latent: a sine and cosine code of it, and a scaled copy with a second harmonic.
const latent = normal(key(5), [48, 2])
const viewA = concat([sin(latent), cos(latent)], 1)
const viewB = concat([mul(latent, 0.5), mul(sin(mul(latent, 2)), 0.3)], 1)
const views = { a: viewA, b: viewB }
const small = { hidden: [16], dim: 4, batchSize: 24, learningRate: 0.02 } as const

const run = (options: Parameters<typeof contrastiveDualEncoderAlgorithm>[1], steps: number) =>
  runAlgorithm(contrastiveDualEncoderAlgorithm(views, { ...options, steps }), { maxSteps: steps, key: key(0) })

describe('contrastiveDualEncoder', () => {
  it('learns to find the partner of a row in the other view, from chance', () => {
    const start = run({ ...small, temperature: 0.1 }, 0).state
    expect(start.retrieval).toBeLessThan(0.15)
    const end = run({ ...small, temperature: 0.1 }, 250).state
    expect(end.retrieval).toBeGreaterThan(0.7)
    expect(end.alignment).toBeGreaterThan(start.alignment)
  })

  it('learns with the sigmoid loss as well, and keeps a fixed temperature fixed', () => {
    const end = run({ ...small, loss: 'sigmoid', temperature: 0.2 }, 250).state
    expect(end.retrieval).toBeGreaterThan(0.7)
    expect(end.temperature).toBe(0.2)
  })

  it('learns the temperature from 0.07 downwards when the pairs separate, and not below the clamp of 0.01', () => {
    const end = run(small, 250).state
    expect(end.temperature).toBeLessThan(0.07)
    expect(end.temperature).toBeGreaterThanOrEqual(0.01 - 1e-12)
  })

  it('leaves a frozen tower as it started and trains the other against it', () => {
    const base = run({ ...small, temperature: 0.1 }, 100).state
    const locked = run({ ...small, temperature: 0.1, freeze: 'a', start: { a: base.a } }, 100).state
    expect(locked.a).toEqual(base.a)
    expect(locked.b).not.toEqual(base.b)
    // The frozen tower's embeddings are the ones it gave before.
    const before = run({ ...small, temperature: 0.1, start: { a: base.a } }, 0).state.embeddingsA
    expect(toArray(locked.embeddingsA)).toEqual(toArray(before))
    expect(locked.retrieval).toBeGreaterThan(0.5)
  })

  it('reports the alignment, the gap and the retrieval of the embeddings it holds', () => {
    const s = run({ ...small, temperature: 0.1 }, 30).state
    const za = toArray(s.embeddingsA) as number[][]
    const zb = toArray(s.embeddingsB) as number[][]
    const dot = (u: number[], v: number[]): number => u.reduce((acc, x, i) => acc + x * (v[i] ?? 0), 0)
    const diagonal = za.map((u, i) => dot(u, zb[i] as number[]))
    expect(s.alignment).toBeCloseTo(diagonal.reduce((p, q) => p + q, 0) / diagonal.length, 12)
    const meanOf = (z: number[][]): number[] =>
      (z[0] ?? []).map((_, j) => z.reduce((acc, r) => acc + (r[j] ?? 0), 0) / z.length)
    const [ma, mb] = [meanOf(za), meanOf(zb)]
    expect(s.gap).toBeCloseTo(Math.hypot(...ma.map((x, j) => x - (mb[j] ?? 0))), 12)
    for (const row of za) expect(dot(row, row)).toBeCloseTo(1, 12)
  })

  it('embeds, transforms and retrieves as a fitted estimator, and agrees with the algorithm', () => {
    const fitted = contrastiveDualEncoder({ ...small, temperature: 0.1, steps: 150 }).fit(
      { x: viewA, y: viewB },
      { key: key(0) },
    )
    const state = runAlgorithm(contrastiveDualEncoderAlgorithm(views, { ...small, temperature: 0.1, steps: 150 }), {
      maxSteps: 150,
      key: key(0),
    }).state
    const embedded = fitted.embed(viewA, 'a')
    expect(embedded.shape).toEqual([48, 4])
    toFlat(embedded).forEach((v, i) => {
      expect(v).toBeCloseTo(toFlat(state.embeddingsA)[i] ?? Number.NaN, 10)
    })
    expect(toFlat(fitted.transform(viewA))).toEqual(toFlat(embedded))
    const top = fitted.retrieve(viewA, 'a', viewB, 3)
    expect(top.shape).toEqual([48, 3])
    const first = toFlat(fitted.retrieve(viewA, 'a', viewB, 1))
    const hits = first.filter((j, i) => j === i).length
    expect(hits / 48).toBeCloseTo(state.retrieval, 1)
    // Zero-shot use: the other direction retrieves rows of the first view.
    expect(fitted.retrieve(viewB, 'b', viewA, 1).shape).toEqual([48, 1])
    expect(fitted.temperature).toBeCloseTo(0.1, 12)
  })

  it('refuses views with different rows, too few rows and settings out of range', () => {
    const code = (f: () => unknown): string | undefined => {
      try {
        f()
      } catch (e) {
        return e instanceof OmaiError ? e.code : 'other'
      }
      return undefined
    }
    const row = (n: number): Tensor => sliceAxis(viewA, 0, 0, n) as Tensor
    expect(code(() => contrastiveDualEncoderAlgorithm({ a: viewA, b: row(40) }))).toBe('shape')
    expect(code(() => contrastiveDualEncoderAlgorithm({ a: row(1), b: row(1) }))).toBe('shape')
    expect(code(() => contrastiveDualEncoderAlgorithm(views, { dim: 1 }))).toBe('value')
    expect(code(() => contrastiveDualEncoderAlgorithm(views, { hidden: [0] }))).toBe('value')
    expect(code(() => contrastiveDualEncoderAlgorithm(views, { temperature: 0 }))).toBe('value')
    expect(code(() => contrastiveDualEncoderAlgorithm(views, { learningRate: -1 }))).toBe('value')
    expect(code(() => contrastiveDualEncoderAlgorithm(views, { freeze: 'c' as 'a' }))).toBe('value')
    expect(code(() => contrastiveDualEncoder({ steps: -1 }))).toBe('value')
  })
})

describe('contrastiveDualEncoder as linear heads over frozen features', () => {
  // Two views of six shared factors with four private ones each: 300 pairs to train on and 100 held out.
  const knobs = { n: 400, latent: 6, viewA: 20, viewB: 16, noise: 0.5, privateA: 4, privateB: 4 }
  const { data } = generate(twoViews, { knobs, key: key(1) })
  const x = data.x as Tensor
  const y = data.y as Tensor
  const train = { x: sliceAxis(x, 0, 0, 300) as Tensor, y: sliceAxis(y, 0, 0, 300) as Tensor }
  const test = { x: sliceAxis(x, 0, 300, 400) as Tensor, y: sliceAxis(y, 0, 300, 400) as Tensor }

  it.each(['softmax', 'sigmoid'] as const)('finds the partner of pairs it never saw: %s', (loss) => {
    const fitted = contrastiveDualEncoder({ hidden: [], dim: 16, loss, batchSize: 64, steps: 150 }).fit(train, {
      key: key(1),
    })
    // Chance is 0.01.
    expect(fitted.recall(test)).toBeGreaterThan(0.6)
    expect(fitted.recall(test, 10)).toBeGreaterThan(0.95)
    expect(fitted.score(test)).toBe(fitted.recall(test))
  })

  it('gives the cosines of all pairs, and takes the optimiser and activation as slots', () => {
    const fitted = contrastiveDualEncoder({
      hidden: [8],
      activation: 'tanh',
      dim: 5,
      steps: 10,
      optimiser: { kind: 'sgd', momentum: 0.9 },
    }).fit(train, { key: key(2) })
    const cosines = fitted.similarity(sliceAxis(test.x, 0, 0, 3) as Tensor, test.y)
    expect(cosines.shape).toEqual([3, 100])
    expect(toFlat(cosines).every((c) => Math.abs(c) <= 1 + 1e-12)).toBe(true)
    const first = fitted.retrieve(test.x, 'a', test.y, 3)
    expect(first.shape).toEqual([100, 3])
    const row = toFlat(cosines).slice(0, 100)
    expect(toFlat(first)[0]).toBe(row.indexOf(Math.max(...row)))
  })

  it('refuses a bias that is not finite', () => {
    expect(() => contrastiveDualEncoder({ bias: Number.NaN }).fit(train)).toThrow(/bias/)
  })
})
