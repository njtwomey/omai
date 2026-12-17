import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { add, arange, mul, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { stepBeamSearch, stepBeamSearchAlgorithm } from './step-beam.ts'

type Path = readonly number[]

// Digits 0 to 2 at three positions. The score of a prefix is a sum over its digits, and the full path 1, 2, 1 has a bonus
// that greedy search cannot see: its first digit scores less than 0 and its prefix 1, 2 ranks third after two digits.
const table = [
  [3, 2, 2.5],
  [0, 1, 4],
  [0, 2, 1],
]
const scoreOf = (p: Path): number => {
  let total = p.reduce((s, d, i) => s + (table[i]?.[d] ?? 0), 0)
  if (p.length === 3 && p[0] === 1 && p[1] === 2 && p[2] === 1) total += 10
  return total
}
const digits = (p: Path, count: number): Path[] => [0, 1, 2].slice(0, count).map((d) => [...p, d])
const all = (): Path[] => {
  const out: Path[] = []
  for (const a of [0, 1, 2]) for (const b of [0, 1, 2]) for (const c of [0, 1, 2]) out.push([a, b, c])
  return out
}

describe('stepBeamSearch', () => {
  const options = (width: number, branching: number) => ({
    expand: digits,
    score: scoreOf,
    width,
    branching,
    depth: 3,
  })

  it('is greedy with one prefix and exhaustive with room for all of them', () => {
    const greedy = stepBeamSearch([] as Path, options(1, 3))
    // The best digit at each step given the ones before it.
    expect(greedy.best).toEqual([0, 2, 1])
    expect(scoreOf(greedy.best)).toBe(9)
    const exhaustive = stepBeamSearch([] as Path, options(27, 3))
    const best = all().reduce((a, b) => (scoreOf(b) > scoreOf(a) ? b : a))
    expect(exhaustive.best).toEqual(best)
    expect(best).toEqual([1, 2, 1])
    expect(scoreOf(exhaustive.best)).toBeGreaterThan(scoreOf(greedy.best))
  })

  it('finds the bonus path once the beam is wide enough to keep its prefix', () => {
    const narrow = stepBeamSearch([] as Path, options(2, 3))
    const wide = stepBeamSearch([] as Path, options(3, 3))
    expect(scoreOf(narrow.best)).toBeLessThan(scoreOf(wide.best))
    expect(wide.best).toEqual([1, 2, 1])
    expect(wide.frontier.length).toBe(3)
    // The frontier is sorted best first.
    const scores = wide.frontier.map(scoreOf)
    expect([...scores].sort((a, b) => b - a)).toEqual(scores)
  })

  it('records a tree with width kept nodes per step and parents that were kept', () => {
    const r = stepBeamSearch([] as Path, {
      expand: (p, count) => Array.from(toFlat(arange(count)), (i) => [...p, i]),
      score: (p) => p.reduce((s, d) => s + d, 0),
      width: 2,
      branching: 3,
      depth: 3,
      record: true,
    })
    const tree = r.tree ?? []
    expect(tree.length).toBe(18)
    expect(r.steps).toBe(3)
    for (const depth of [1, 2, 3]) {
      const level = tree.filter((n) => n.depth === depth)
      expect(level.length).toBe(6)
      expect(level.filter((n) => n.kept).length).toBe(2)
    }
    tree.forEach((n, i) => {
      if (n.depth === 1) expect(n.parent).toBe(-1)
      else {
        const parent = tree[n.parent]
        expect(n.parent).toBeLessThan(i)
        expect(parent?.depth).toBe(n.depth - 1)
        expect(parent?.kept).toBe(true)
      }
    })
    // Without recording there is no tree.
    expect(stepBeamSearch([] as Path, options(2, 2)).tree).toBeUndefined()
  })

  it('keeps finished states without expanding them, and stops when all are finished', () => {
    const expanded: number[] = []
    const r = stepBeamSearch(0, {
      expand: (s, count) => {
        expanded.push(s)
        return toFlat(add(arange(count), s + 1)).slice(0, 2)
      },
      score: (s) => (s === 4 ? 100 : s),
      done: (s) => s >= 4,
      width: 2,
      branching: 2,
      depth: 10,
      record: true,
    })
    expect(expanded.every((s) => s < 4)).toBe(true)
    expect(r.steps).toBe(3)
    expect(r.frontier).toEqual([4, 4])
    expect(r.best).toBe(4)
  })

  it('draws a different key for each prefix and step, and repeats for the same key', () => {
    const seen: string[] = []
    const make = (seed: number) =>
      stepBeamSearch(0, {
        expand: (_s, count, k) => {
          seen.push(JSON.stringify(k))
          return toFlat(add(mul(uniform(k, [count]), 10), 0))
        },
        score: (s) => s,
        width: 2,
        branching: 2,
        depth: 3,
        key: key(seed),
      })
    const first = make(1)
    expect(new Set(seen).size).toBe(seen.length)
    expect(seen.length).toBe(1 + 2 + 2)
    expect(make(1).frontier).toEqual(first.frontier)
    expect(make(2).frontier).not.toEqual(first.frontier)
  })

  it('returns the root when nothing is written, as an algorithm that logs its progress', () => {
    expect(stepBeamSearch('q', { expand: () => [], score: () => 0, width: 1, branching: 1, depth: 3 }).best).toBe('q')
    expect(stepBeamSearch('q', { expand: () => ['a'], score: () => 0, width: 1, branching: 1, depth: 0 }).best).toBe(
      'q',
    )
    const alg = stepBeamSearchAlgorithm(0, {
      expand: (s) => [s + 1],
      score: (s) => s,
      width: 1,
      branching: 1,
      depth: 4,
    })
    const run = runAlgorithm(alg, { maxSteps: 10, seed: 0 })
    expect(run.status).toBe('completed')
    expect(run.state.step).toBe(4)
    expect(run.state.frontier[0]?.state).toBe(4)
  })

  it('carries on past one candidate with no score, and ends diverged only when none has one', () => {
    const run = (score: (s: number) => number) =>
      runAlgorithm(
        stepBeamSearchAlgorithm(0, {
          expand: (s, count) => toFlat(add(arange(count), s * 10 + 1)),
          score,
          width: 2,
          branching: 5,
          depth: 3,
        }),
        { maxSteps: 3, seed: 0 },
      )
    // State 1 has no score: it is counted and never kept, so its children are never written.
    const one = run((s) => (s === 1 ? Number.NaN : s % 10))
    expect(one.status).toBe('completed')
    expect(one.state.step).toBe(3)
    expect(one.state.frontier.map((l) => l.state)).toEqual([955, 855])
    expect(one.state.tally).toEqual({ succeeded: 29, nan: 1 })
    // With no score at all the root is kept and asked again, and the whole depth is spent.
    const none = run(() => Number.NaN)
    expect(none.status).toBe('diverged')
    // Ten from the root at the first step, five at each later one, as for any kept prefix.
    expect([none.state.step, none.state.tally]).toEqual([3, { succeeded: 0, nan: 20 }])
  })

  it('keeps candidates with no score after the numbered ones when there is a finished state to reach', () => {
    const run = (score: (s: number) => number, width: number) =>
      runAlgorithm(
        stepBeamSearchAlgorithm(0, {
          expand: (s, count) => toFlat(add(arange(count), s * 10 + 1)),
          score,
          done: (s) => s >= 100,
          width,
          branching: 2,
          depth: 5,
        }),
        { maxSteps: 5, seed: 0 },
      )
    // Without a score in sight the prefixes are kept in the order written, as far as the finished states.
    const none = run(() => Number.NaN, 2)
    expect(none.state.frontier.map((l) => [l.state >= 100, l.finished])).toEqual([
      [true, true],
      [true, true],
    ])
    expect([none.status, none.state.tally.succeeded]).toEqual(['diverged', 0])
    // Only the second child of each prefix has a score: it is preferred, and the other fills the place left.
    const some = run((s) => (s % 10 === 2 ? s : Number.NaN), 1)
    expect(some.state.frontier.map((l) => l.state)).toEqual([222])
    expect(some.status).toBe('completed')
    expect(some.state.tally.nan).toBeGreaterThan(0)
  })

  it('refuses a width, branching or depth that is not an integer in range', () => {
    const base = { expand: () => [], score: () => 0, width: 1, branching: 1, depth: 1 }
    expect(() => stepBeamSearch(0, { ...base, width: 0 })).toThrow(/width/)
    expect(() => stepBeamSearch(0, { ...base, branching: 1.5 })).toThrow(/branching/)
    expect(() => stepBeamSearch(0, { ...base, depth: -1 })).toThrow(/depth/)
  })
})
