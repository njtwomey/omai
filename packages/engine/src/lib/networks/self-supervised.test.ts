import { describe, expect, it } from 'vitest'
import { digits } from '../datasets/index.ts'
import { multinomial } from '../linear/index.ts'
import { smoothSolverConfig } from '../optim/index.ts'
import { key, normal, permutation } from '../random/index.ts'
import {
  add,
  div,
  mean,
  mul,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
} from '../tensor/index.ts'
import { Log, type Stepped } from '../trace/index.ts'
import { byol, simclr } from './self-supervised.ts'
import { viewMakers } from './views.ts'

const x = div(digits().x, 16) as Tensor
const labels = Array.from(toFlat(digits().y as Tensor))

/** Two blobs of rows of five features, three apart in each. */
const blobs = (n: number): Tensor =>
  add(normal(key(3), [n, 5]), mul(tensor(Array.from({ length: n }, (_, i) => [i % 2])), 3)) as Tensor

/** The share of test rows a logistic regression fitted to a few labelled rows of each class gets right. */
function probe(train: Tensor, y: readonly number[], test: Tensor, truth: readonly number[], perClass: number): number {
  const count = new Array<number>(10).fill(0)
  const chosen: number[] = []
  for (const [i, c] of y.entries()) {
    if ((count[c] as number) < perClass) {
      count[c] = (count[c] as number) + 1
      chosen.push(i)
    }
  }
  const few = take(train, chosen, 0) as Tensor
  const centre = mean(few, 0, true)
  const spread = sqrt(add(mean(square(sub(few, centre)), 0, true), 1e-4))
  const scaled = (t: TensorLike): Tensor => div(sub(t, centre), spread) as Tensor
  const solver = smoothSolverConfig({ kind: 'lbfgs' })
  const model = multinomial({ alpha: 0.1, solver }).fit({ x: scaled(few), y: chosen.map((i) => y[i] as number) })
  const predicted = toFlat(model.predict(scaled(test)))
  return truth.reduce((right, c, i) => right + (predicted[i] === c ? 1 : 0), 0) / truth.length
}

const last = (series: unknown): number => toFlat((series as { values: Tensor }).values).at(-1) as number

describe('viewMakers', () => {
  const rows = take(x, [0, 1, 2, 3, 4, 5, 6, 7], 0) as Tensor

  it('leaves pictures as they are when nothing is turned on, in one channel and in two', () => {
    const still = { rotation: 0, scale: 0, shift: 0, shear: 0, noise: 0, intensity: 0 }
    const plain = viewMakers.make({ kind: 'image', ...still, height: 0, channels: 1 })(rows)
    expect(toFlat(plain(rows, key(0)))).toEqual(toFlat(rows))
    const wide = normal(key(1), [3, 12])
    const layered = viewMakers.make({ kind: 'image', ...still, height: 2, channels: 2 })(wide)
    const before = toFlat(wide)
    for (const [i, v] of toFlat(layered(wide, key(0))).entries()) expect(v).toBeCloseTo(before[i] as number, 12)
  })

  it('swaps entries only for values the same column takes, at about the share asked for', () => {
    const table = Array.from({ length: 400 }, (_, i) => [i, 1000 + i, 2000 + i])
    const view = viewMakers.make({ kind: 'tabular', corrupt: 0.3, noise: 0 })(table)
    const out = toArray(view(table, key(2))) as number[][]
    const changed = out.reduce((n, r, i) => n + r.filter((v, j) => v !== j * 1000 + i).length, 0) / 1200
    expect(changed).toBeGreaterThan(0.25)
    expect(changed).toBeLessThan(0.35)
    for (const r of out) for (const [j, v] of r.entries()) expect(Math.floor(v / 1000)).toBe(j)
  })

  it('refuses a row that is not a picture of the height and channels given', () => {
    const make = viewMakers.make({ kind: 'image', height: 3, channels: 1 })
    expect(() => make(normal(key(1), [2, 8]))).toThrow(/picture/)
  })
})

describe('simclr', () => {
  it('learns from 384 digits without labels a code that a few labels read better than the pixels', () => {
    const order = Array.from(permutation(key(1), 1797).data)
    const test = order.slice(0, 450)
    const train = order.slice(450, 834)
    const [rows, held] = [take(x, train, 0) as Tensor, take(x, test, 0) as Tensor]
    const [y, truth] = [train.map((i) => labels[i] as number), test.map((i) => labels[i] as number)]
    // Narrower than the defaults, so that the test stays short.
    const narrow = { hidden: [128], code: 64, projectionHidden: 64, projection: 32 }
    const encoder = simclr({ views: { kind: 'image' }, ...narrow, epochs: 25 }).fit({ x: rows }, { key: key(1) })
    const codes = probe(encoder.transform(rows), y, encoder.transform(held), truth, 3)
    const pixels = probe(rows, y, held, truth, 3)
    // Three labels of each digit: the pixels are the baseline, on the same rows and the same probe.
    expect(codes).toBeGreaterThan(pixels + 0.02)
    expect(codes).toBeGreaterThan(0.82)
  })

  it('records the spread, the rank, the alignment and, with labels, the neighbours of its codes', () => {
    const data = blobs(60)
    const y = Array.from({ length: 60 }, (_, i) => i % 2)
    const model = simclr({ code: 8, hidden: [16], projection: 4, epochs: 4, batchSize: 30 }).withObservables({
      fit: {
        'ssl/spread': true,
        'ssl/effectiveRank': true,
        'ssl/alignment': true,
        'ssl/uniformity': true,
        'ssl/knnAccuracy': true,
        'ssl/code': Log({ every: 4 }),
      },
      predict: 'all',
    })
    const fitted = model.fit({ x: data, y }, { key: key(0) })
    expect(last(fitted.observed['ssl/spread'])).toBeGreaterThan(0.3)
    expect(last(fitted.observed['ssl/effectiveRank'])).toBeGreaterThan(1)
    expect(last(fitted.observed['ssl/uniformity'])).toBeLessThan(-0.5)
    expect(last(fitted.observed['ssl/alignment'])).toBeLessThan(2)
    expect(last(fitted.observed['ssl/knnAccuracy'])).toBeGreaterThan(0.9)
    const codes = fitted.observed['ssl/code'] as Stepped<readonly { readonly shape: readonly number[] }[]>
    expect(codes.values.at(-1)?.shape).toEqual([60, 8])
    const q = fitted.query(data)
    expect(toFlat(q.observed['query/code'])).toEqual(toFlat(fitted.transform(data)))
    expect(q.observed['query/projection'].shape).toEqual([60, 4])
    expect(toFlat(q.predicted)).toEqual(toFlat(fitted.transform(data)))
    // The labels are a monitor: the network is the one fitted without them.
    const blind = simclr({ code: 8, hidden: [16], projection: 4, epochs: 4, batchSize: 30 }).fit(
      { x: data },
      { key: key(0) },
    )
    expect(toFlat(blind.transform(data))).toEqual(toFlat(fitted.transform(data)))
  })

  it('steps, comes back from its parameters, and holds rows out for a validation loss', () => {
    const data = blobs(40)
    const estimator = simclr({
      code: 4,
      hidden: [8],
      projection: 3,
      epochs: 2,
      batchSize: 10,
      validationFraction: 0.25,
    })
    const fitted = estimator.fit({ x: data }, { key: key(0) })
    const again = estimator.revive(fitted.params)
    expect(toFlat(again.transform(data))).toEqual(toFlat(fitted.transform(data)))
    expect(toFlat(again.project(data))).toEqual(toFlat(fitted.project(data)))
    expect(fitted.run.events.some((e) => e.type === 'metric' && e.name === 'eval/loss')).toBe(true)
    const session = estimator.session({ x: data }, { key: key(0) })
    session.advance()
    session.advance()
    expect(session.t).toBeGreaterThanOrEqual(2)
    expect(session.fittedAt(2).transform?.(data).shape).toEqual([40, 4])
    const [first, second] = fitted.views(data, { key: key(5) })
    expect(toFlat(first)).not.toEqual(toFlat(second))
    expect(estimator.with({ code: 6 }).fit({ x: data }).transform(data).shape).toEqual([40, 6])
  })

  it('refuses settings it cannot train with', () => {
    const data = blobs(10)
    expect(() => simclr({ code: 0 }).fit({ x: data })).toThrow(/code/)
    expect(() => simclr({ temperature: -1 }).fit({ x: data })).toThrow()
    expect(() => simclr({ batchSize: 1 }).fit({ x: data })).toThrow(/two rows/)
  })
})

describe('byol', () => {
  const data = blobs(80)
  const small = { code: 8, hidden: [16], projectionHidden: 16, projection: 4, epochs: 30, batchSize: 40 }
  const watched = (changes: Parameters<typeof byol>[0]) =>
    byol({ ...small, ...changes })
      .withObservables({ fit: { 'ssl/spread': true, 'byol/targetGap': true, 'train/loss': true } })
      .fit({ x: data }, { key: key(0) })

  it('collapses without a predictor and a stopped gradient, and the spread says so', () => {
    const fitted = watched({ predictor: false, stopGradient: false, normalisation: 'none' })
    expect(last(fitted.observed['ssl/spread'])).toBeLessThan(0.05)
    // The loss is satisfied all the same: that is why the loss alone cannot be trusted.
    expect(last(fitted.observed['train/loss'])).toBeLessThan(0.01)
    expect(last(fitted.observed['byol/targetGap'])).toBe(0)
  })

  it('keeps its codes apart with them, with a target that trails the trained network', () => {
    const fitted = watched({})
    expect(last(fitted.observed['ssl/spread'])).toBeGreaterThan(0.3)
    expect(last(fitted.observed['byol/targetGap'])).toBeGreaterThan(0)
    const again = byol(small).revive(fitted.params)
    expect(toFlat(again.transform(data))).toEqual(toFlat(fitted.transform(data)))
  })

  it('is SimSiam at momentum 0, with no target to trail', () => {
    const fitted = watched({ momentum: 0 })
    expect(last(fitted.observed['byol/targetGap'])).toBe(0)
    expect(last(fitted.observed['ssl/spread'])).toBeGreaterThan(0.3)
    expect(() => byol({ momentum: 2 }).fit({ x: data })).toThrow(/momentum/)
  })
})
