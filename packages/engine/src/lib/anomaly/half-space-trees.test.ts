import { describe, expect, it } from 'vitest'
import { rocAucScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { type HalfSpaceForest, halfSpaceForest, halfSpaceTrees } from './half-space-trees.ts'

/** A stream that alternates between two clusters, with a row in the empty middle every so often. */
function stream(n = 1200): { readonly x: number[][]; readonly y: number[] } {
  const noise = toArray(normal(key(1), [n, 2])) as number[][]
  const y = noise.map((_, i) => (i >= 300 && i % 37 === 0 ? 1 : 0))
  const x = noise.map((p, i) => {
    const centre = y[i] === 1 ? 0 : i % 2 === 0 ? -3 : 3
    const width = y[i] === 1 ? 0.2 : 0.5
    return [centre + width * (p[0] as number), centre + width * (p[1] as number)]
  })
  return { x, y }
}

const auc = (y: readonly number[], scores: Parameters<typeof rocAucScore>[1]): number =>
  rocAucScore(y, scores).estimate.value

/** The mass of every node, counted by walking each row down each tree: what the forest should hold. */
function recount(forest: HalfSpaceForest, rows: readonly (readonly number[])[]): number[] {
  const internal = 2 ** forest.height - 1
  const nodes = 2 * internal + 1
  const mass = new Map<number, number>()
  for (const row of rows)
    for (let tree = 0; tree < forest.trees; tree++) {
      let node = 0
      for (let depth = 0; depth <= forest.height; depth++) {
        const at = tree * nodes + node
        mass.set(at, (mass.get(at) ?? 0) + 1)
        const s = tree * internal + node
        if (depth < forest.height)
          node = 2 * node + ((row[forest.split[s] as number] as number) < (forest.at[s] as number) ? 1 : 2)
      }
    }
  return Array.from({ length: forest.trees * nodes }, (_, i) => mass.get(i) ?? 0)
}

describe('half-space trees', () => {
  const { x, y } = stream()

  it('holds the masses of the last complete window', () => {
    const { params } = halfSpaceTrees({ trees: 4, height: 5, window: 100 }).fit({ x: x.slice(0, 350) })
    const { model } = params
    const unit = (r: readonly number[]) =>
      r.map((v, j) => (v - (model.lower[j] as number)) / (model.range[j] as number))
    expect(model.windows).toBe(3)
    expect(model.count).toBe(50)
    expect(model.reference).toEqual(recount(model.forest, x.slice(200, 300).map(unit)))
    expect(model.latest).toEqual(recount(model.forest, x.slice(300, 350).map(unit)))
  })

  it('splits each box at its middle', () => {
    const forest = halfSpaceForest(1, { trees: 3, height: 3 }, key(2))
    for (let tree = 0; tree < 3; tree++) {
      const [root, left, right] = [0, 1, 2].map((i) => forest.at[tree * 7 + i] as number) as [number, number, number]
      expect((left + right) / 2).toBeCloseTo(root, 12)
    }
  })

  it('scores a query as the stream scored its rows: the loop and the tensor walk agree to the bit', () => {
    // Up to the second window every row is scored against the masses of the first, which is what a query sees.
    const rows = x.slice(0, 190)
    const { model } = halfSpaceTrees({ trees: 7, height: 6, window: 100 }).fit({ x: rows }).params
    expect(model.windows).toBe(1)
    const fitted = halfSpaceTrees({ trees: 7, height: 6, window: 100 }).fit({ x: rows })
    expect(toFlat(fitted.anomalyScores(rows))).toEqual(model.scores)
  })

  it('finds rows between two clusters, which distance from the mean ranks last', () => {
    const fitted = halfSpaceTrees({ window: 250, contamination: 0.03 }).fit({ x }, { key: key(0) })
    expect(
      auc(
        y,
        x.map((r) => Math.hypot(r[0] as number, r[1] as number)),
      ),
    ).toBeLessThan(0.05)
    expect(auc(y, fitted.params.model.scores)).toBeGreaterThan(0.99)
    expect(auc(y, fitted.anomalyScores(x))).toBeGreaterThan(0.99)
  })

  it('forgets an old distribution after a window', () => {
    const moved = toArray(normal(key(3), [400, 2])) as number[][]
    const before = x.slice(0, 200)
    const after = moved.map((r) => r.map((v) => 8 + 0.5 * v))
    const fitted = halfSpaceTrees({ window: 100 }).fit({ x: before }, { key: key(0) })
    const first = fitted.update(after.slice(0, 100))
    const later = halfSpaceTrees({ window: 100 }).revive(first.params).update(after.slice(100, 300))
    const average = (s: ArrayLike<number>) => Array.from(s).reduce((a, v) => a + v, 0) / s.length
    expect(average(toFlat(first.scores))).toBeGreaterThan(0.9)
    expect(average(toFlat(later.scores))).toBeLessThan(0.5)
  })

  it('goes on from where a fit stopped as one fit over the whole stream would', () => {
    const estimator = halfSpaceTrees({ window: 100 })
    const whole = estimator.fit({ x: x.slice(0, 500) }, { key: key(0) })
    const half = estimator.fit({ x: x.slice(0, 230) }, { key: key(0) })
    const rest = half.update(x.slice(230, 500))
    expect([...half.params.model.scores, ...toFlat(rest.scores)]).toEqual(whole.params.model.scores)
    expect(rest.params.model.reference).toEqual(whole.params.model.reference)
  })

  it('is stepped a row at a time', () => {
    const estimator = halfSpaceTrees({ window: 20, trees: 5, height: 4 })
    const data = { x: x.slice(0, 50) }
    const session = estimator.session(data, { key: key(0), logs: 'all' })
    session.advance()
    const windows = session
      .run()
      .events.flatMap((e) => (e.type === 'metric' && e.name === 'stream/windows' ? [e.value] : []))
    expect(windows.at(-1)).toBe(2)
    expect(windows.length).toBe(51)
    expect(session.fittedAt(20).params.model.windows).toBe(1)
  })
})
