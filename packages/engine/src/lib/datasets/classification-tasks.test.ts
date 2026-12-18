import { describe, expect, it } from 'vitest'
import { type ClassificationData, type Generated, generate } from '../data/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { feasibilityTask, lineThresholdProblem, twoViewClasses } from './classification-tasks.ts'

type Rule = (x: never) => never
const rows = (x: never): number[][] => toArray(x) as number[][]
const accuracy = (predicted: readonly number[], y: readonly number[]): number =>
  predicted.filter((p, i) => p === y[i]).length / y.length

describe('lineThresholdProblem', () => {
  it('labels points by the threshold, leaves the gap around it empty, and flips none without noise', () => {
    const { data, truth } = generate(lineThresholdProblem, {
      knobs: { n: 500, threshold: 0.5, margin: 0.2 },
      key: key(1),
    })
    const x = toFlat(data.x)
    const y = toFlat(data.y)
    for (const [i, v] of x.entries()) {
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThanOrEqual(1)
      expect(Math.abs(v - 0.5)).toBeGreaterThanOrEqual(0.1 - 1e-12)
      expect(y[i]).toBe(v > 0.5 ? 1 : 0)
    }
    expect(toFlat((truth.latents ?? {})['clean'] as never)).toEqual(y)
  })

  it('has a version space holding the threshold, inside which every threshold fits the data and outside none does', () => {
    const { data, truth } = generate(lineThresholdProblem, { knobs: { n: 40, threshold: 0.4 }, key: key(2) })
    const [lo, hi] = (truth.extra as { versionSpace: [number, number] }).versionSpace
    expect(lo).toBeLessThanOrEqual(0.4)
    expect(hi).toBeGreaterThan(0.4)
    const x = toFlat(data.x)
    const y = toFlat(data.y)
    const errors = (h: number): number => x.filter((v, i) => (v > h ? 1 : 0) !== y[i]).length
    for (let i = 0; i <= 200; i++) {
      const h = i / 200
      if (h > lo && h < hi) expect(errors(h), String(h)).toBe(0)
      else if (h < lo - 1e-9 || h >= hi + 1e-9) expect(errors(h), String(h)).toBeGreaterThan(0)
    }
  })

  it('has a version space that shrinks as points come in', () => {
    const width = (n: number): number => {
      const { truth } = generate(lineThresholdProblem, { knobs: { n }, key: key(3) })
      const [lo, hi] = (truth.extra as { versionSpace: [number, number] }).versionSpace
      return hi - lo
    }
    expect(width(2000)).toBeLessThan(width(20))
    expect(width(2000)).toBeLessThan(0.01)
  })

  it('has the true error of a threshold, and a Bayes rule whose error is the flip rate', () => {
    const knobs = { n: 200_000, threshold: 0.5, margin: 0.1, flip: 0.1 }
    const { data, truth } = generate(lineThresholdProblem, { knobs, key: key(4) })
    const x = toFlat(data.x)
    const y = toFlat(data.y)
    const trueError = (truth.extra as { trueError: (h: number) => number }).trueError
    for (const h of [0.2, 0.5, 0.7, 0.95]) {
      const empirical = x.filter((v, i) => (v > h ? 1 : 0) !== y[i]).length / x.length
      expect(empirical, String(h)).toBeCloseTo(trueError(h), 2)
    }
    expect(trueError(0.5)).toBeCloseTo(0.1, 12)
    expect(truth.bayesError).toBe(0.1)
    const post = toArray(truth.posterior?.(data.x) as never) as number[][]
    expect(post.every((r) => Math.abs((r[0] as number) + (r[1] as number) - 1) < 1e-12)).toBe(true)
    const bayes = post.map((r) => ((r[1] as number) > (r[0] as number) ? 1 : 0))
    expect(1 - accuracy(bayes, y)).toBeCloseTo(0.1, 2)
  })

  it('has no version space with flipped labels, and the same data for the same key', () => {
    const { truth } = generate(lineThresholdProblem, { knobs: { flip: 0.2 }, key: key(5) })
    expect((truth.extra as { versionSpace?: unknown }).versionSpace).toBeUndefined()
    const a = generate(lineThresholdProblem, { key: key(6) }).data
    expect(toFlat(generate(lineThresholdProblem, { key: key(6) }).data.x)).toEqual(toFlat(a.x))
  })
})

describe('feasibilityTask', () => {
  it('labels points by the rule in the truth, positive slack being feasible', () => {
    for (const shape of ['polytope', 'ball', 'ring'] as const) {
      const { data, truth } = generate(feasibilityTask, { knobs: { n: 400, shape, dimensions: 3 }, key: key(1) })
      const extra = truth.extra as { feasible: Rule }
      expect(toFlat(extra.feasible(data.x as never))).toEqual(toFlat(data.y))
      const slack = toFlat((truth.latents ?? {})['slack'] as never)
      for (const [i, s] of slack.entries()) expect(s > 0).toBe(toFlat(data.y)[i] === 1)
      expect(truth.bayesError).toBe(0)
    }
  })

  it('has a ball of the stated radius, a ring with a hole, and a polytope that contains the ball', () => {
    const ball = generate(feasibilityTask, { knobs: { n: 2000, shape: 'ball', radius: 0.7 }, key: key(2) })
    const inside = rows(ball.data.x as never).map((r) => Math.hypot(...r) <= 0.7)
    expect(toFlat(ball.data.y)).toEqual(inside.map((b) => (b ? 1 : 0)))
    const share = (ball.truth.extra as { feasibleShare: () => number }).feasibleShare()
    expect(share).toBeCloseTo((Math.PI * 0.7 ** 2) / 4, 1)

    const ring = generate(feasibilityTask, { knobs: { n: 10, shape: 'ring', radius: 0.8 }, key: key(3) })
    const ringRule = (ring.truth.extra as { feasible: Rule }).feasible
    expect(toFlat(ringRule([[0, 0]] as never))).toEqual([0])
    expect(toFlat(ringRule([[0.6, 0]] as never))).toEqual([1])
    expect(toFlat(ringRule([[0.95, 0]] as never))).toEqual([0])

    const poly = generate(feasibilityTask, {
      knobs: { n: 10, shape: 'polytope', constraints: 6, radius: 0.7 },
      key: key(4),
    })
    const normals = toArray((poly.truth.extra as { normals: never }).normals) as number[][]
    expect(normals).toHaveLength(6)
    for (const row of normals) expect(Math.hypot(...row)).toBeCloseTo(1, 12)
    const inBall = ball.data.x
    const polyRule = (poly.truth.extra as { feasible: Rule }).feasible
    const ballLabels = toFlat(ball.data.y)
    const polyLabels = toFlat(polyRule(inBall as never))
    for (const [i, b] of ballLabels.entries()) if (b === 1) expect(polyLabels[i]).toBe(1)
  })

  it('has a one-hot posterior equal to the label, and the dimension asked for', () => {
    const { data, truth } = generate(feasibilityTask, { knobs: { n: 50, dimensions: 5 }, key: key(5) })
    expect(data.x.shape).toEqual([50, 5])
    const post = rows(truth.posterior?.(data.x) as never)
    const y = toFlat(data.y)
    for (const [i, p] of post.entries()) expect(p).toEqual(y[i] === 1 ? [0, 1] : [1, 0])
  })
})

describe('twoViewClasses', () => {
  const big = (knobs: Record<string, number>): Generated<ClassificationData> =>
    generate(twoViewClasses, { knobs, key: key(1) })

  it('stacks the two views, view 1 first, and names the columns', () => {
    const { data, truth } = generate(twoViewClasses, { knobs: { n: 30, dims1: 2, dims2: 3 }, key: key(1) })
    expect(data.x.shape).toEqual([30, 5])
    expect(data.featureNames).toEqual(['a0', 'a1', 'b0', 'b1', 'b2'])
    expect((truth.extra as { views: number[][] }).views).toEqual([
      [0, 2],
      [2, 5],
    ])
  })

  it('has a posterior whose Bayes rule has the error in the truth, and each view alone does worse', () => {
    const { data, truth } = big({ n: 30_000, classes: 3, dims1: 2, dims2: 3, separation1: 1.5, separation2: 1.5 })
    const y = toFlat(data.y)
    const argmaxRows = (p: number[][]): number[] => p.map((r) => r.indexOf(Math.max(...r)))
    const joint = argmaxRows(rows(truth.posterior?.(data.x) as never))
    expect(1 - accuracy(joint, y)).toBeCloseTo(truth.bayesError as number, 1)
    const extra = truth.extra as { viewPosteriors: Rule[]; viewBayesErrors: number[] }
    for (const [v, f] of extra.viewPosteriors.entries()) {
      const alone = argmaxRows(rows(f(data.x as never)))
      expect(1 - accuracy(alone, y), String(v)).toBeCloseTo(extra.viewBayesErrors[v] as number, 1)
      expect(extra.viewBayesErrors[v] as number).toBeGreaterThan(truth.bayesError as number)
    }
  })

  it('has views that are independent within a class and dependent overall', () => {
    const { data } = big({ n: 40_000, classes: 2, dims1: 2, dims2: 2, separation1: 4, separation2: 4 })
    const x = rows(data.x as never)
    const y = toFlat(data.y)
    const corr = (idx: number[], j: number, l: number): number => {
      const a = idx.map((i) => (x[i] as number[])[j] as number)
      const b = idx.map((i) => (x[i] as number[])[l] as number)
      const ma = a.reduce((t, v) => t + v, 0) / a.length
      const mb = b.reduce((t, v) => t + v, 0) / b.length
      let ab = 0
      let aa = 0
      let bb = 0
      for (const [i, v] of a.entries()) {
        ab += (v - ma) * ((b[i] as number) - mb)
        aa += (v - ma) ** 2
        bb += ((b[i] as number) - mb) ** 2
      }
      return ab / Math.sqrt(aa * bb)
    }
    const all = Array.from({ length: x.length }, (_, i) => i)
    const zero = all.filter((i) => y[i] === 0)
    const pairs: [number, number][] = [
      [0, 2],
      [0, 3],
      [1, 2],
      [1, 3],
    ]
    for (const [j, l] of pairs) expect(Math.abs(corr(zero, j, l))).toBeLessThan(0.03)
    expect(Math.max(...pairs.map(([j, l]) => Math.abs(corr(all, j, l))))).toBeGreaterThan(0.2)
  })

  it('has posteriors that sum to one', () => {
    const { data, truth } = generate(twoViewClasses, { knobs: { n: 40, classes: 4 }, key: key(2) })
    for (const r of rows(truth.posterior?.(data.x) as never)) expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
  })
})
