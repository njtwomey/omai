import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { attackingPairs, queensLocal } from '../../testing/search.ts'
import { key } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import { metricSeries, policies, recorder, runTree, validateAgainstSchema } from '../trace/index.ts'
import {
  bitFlipNeighbours,
  exponentialSchedule,
  geometricSchedule,
  hillClimbing,
  hillClimbingAlgorithm,
  lateAcceptance,
  localBeamSearch,
  logarithmicSchedule,
  permutationNeighbours,
  randomRestartHillClimbing,
  simulatedAnnealing,
  simulatedAnnealingAlgorithm,
  spaceProblem,
  tabuSearch,
} from './index.ts'

const start = [0, 1, 2, 3, 4, 5, 6, 7]

// The run's own end, after those of any child runs.
const endOf = (rec: ReturnType<typeof recorder>) => rec.run().events.findLast((e) => e.type === 'end')

describe('local search on eight queens', () => {
  it('climbs to a local optimum with no better neighbour, never descending', () => {
    const p = queensLocal(8, start)
    const r = hillClimbing(p)
    expect(['goal', 'local-optimum']).toContain(r.status)
    if (r.status === 'local-optimum') {
      for (const n of p.neighbours(r.state)) expect(p.value(n)).toBeLessThanOrEqual(r.value)
    }
    for (let i = 1; i < r.history.length; i++) expect(r.history[i]).toBeGreaterThanOrEqual(r.history[i - 1] ?? 0)
    for (const variant of ['first-choice', 'stochastic'] as const) {
      const v = hillClimbing(p, { variant, seed: 3 })
      expect(v.value).toBeGreaterThanOrEqual(p.value(start))
    }
  })

  it('solves with sideways moves, restarts, annealing, tabu, beams and late acceptance', () => {
    const p = queensLocal(8)
    const restart = randomRestartHillClimbing(p, { restarts: 200, sideways: 100, seed: 1 })
    expect(restart.status).toBe('goal')
    expect(attackingPairs(restart.state)).toBe(0)
    const tabu = tabuSearch(queensLocal(8, start), { tenure: 10, maxIterations: 500 })
    expect(tabu.status).toBe('goal')
    const late = lateAcceptance(queensLocal(8, start), { length: 20, maxIterations: 20_000, seed: 5 })
    expect(late.status).toBe('goal')
    const anneal = simulatedAnnealing(queensLocal(8, start), {
      schedule: geometricSchedule(2, 0.999, 1e-3),
      maxIterations: 20_000,
      seed: 2,
    })
    expect(anneal.value).toBeGreaterThanOrEqual(-1)
    const beam = localBeamSearch(p, { k: 10, seed: 3 })
    expect(beam.value).toBeGreaterThanOrEqual(-2)
    const stochastic = localBeamSearch(p, { k: 10, stochastic: true, temperature: 0.5, seed: 3, maxIterations: 50 })
    expect(Number.isFinite(stochastic.value)).toBe(true)
  })

  it('traces moves and restarts as child runs', () => {
    const rec = recorder()
    randomRestartHillClimbing(queensLocal(6), { restarts: 3, tracer: rec, policy: policies.teaching, seed: 0 })
    const tree = runTree(rec.run())
    expect(tree.length).toBe(1)
    expect(tree[0]?.children.length).toBeGreaterThan(0)
    const algorithm = simulatedAnnealingAlgorithm(queensLocal(6, [0, 1, 2, 3, 4, 5]))
    const rec2 = recorder()
    simulatedAnnealing(queensLocal(6, [0, 1, 2, 3, 4, 5]), { tracer: rec2, policy: policies.teaching, seed: 1 })
    expect(validateAgainstSchema(rec2.events, algorithm.schema ?? (undefined as never))).toEqual([])
    // The series starts at step 1: there is no temperature before the first step, so no point for it.
    const temperature = metricSeries(rec2.run(), 'temperature')
    expect(temperature.steps[0]).toBe(1)
    expect(temperature.values[0]).toBeCloseTo(20, 12)
    expect(hillClimbingAlgorithm(queensLocal(4, [0, 0, 0, 0])).schema).toBeDefined()
  })

  it('rejects bad options and problems without a start', () => {
    expect(() => hillClimbing({ neighbours: () => [], value: () => 0 })).toThrow()
    expect(() => hillClimbing(queensLocal(4, [0, 1, 2, 3]), { sideways: -1 })).toThrow()
    expect(() => randomRestartHillClimbing({ initial: 0, neighbours: () => [], value: () => 0 })).toThrow()
    expect(() => localBeamSearch(queensLocal(4), { k: 0 })).toThrow()
    expect(() => lateAcceptance(queensLocal(4, [0, 1, 2, 3]), { length: 0 })).toThrow()
    expect(() => geometricSchedule(1, 1)).toThrow()
  })
})

describe('a beam with a start that has no value', () => {
  // Four starts, the first of them outside the domain of the value.
  const problem = () => {
    const starts = [-1, 2, 3, 1]
    let i = 0
    return {
      random: () => starts[i++ % starts.length] as number,
      neighbours: (x: number) => [x - 1, x + 1],
      value: (x: number) => Math.sqrt(x),
    }
  }

  it('still reaches the goal through the other states', () => {
    const r = localBeamSearch({ ...problem(), isGoal: (x: number) => x === 7 }, { k: 4, seed: 0, maxIterations: 50 })
    expect(r.status).toBe('goal')
    expect(r.state).toBe(7)
    expect(r.iterations).toBe(4)
  })

  it('stops at once when no state of the beam has a value', () => {
    const lost = { random: () => -5, neighbours: (x: number) => [x - 1], value: (x: number) => Math.sqrt(x) }
    const r = localBeamSearch(lost, { k: 3, seed: 0, maxIterations: 6 })
    expect(r.iterations).toBe(1)
  })
})

describe('schedules, neighbourhoods and spaces', () => {
  it('cools as specified', () => {
    const T = exponentialSchedule({ k: 10, lambda: 0.1, limit: 5 })
    expect(T(1)).toBeCloseTo(10 * Math.exp(-0.1), 14)
    expect(T(5)).toBe(0)
    expect(geometricSchedule(1, 0.5, 0.2)(3)).toBe(0)
    expect(logarithmicSchedule(1, 3)(3)).toBe(0)
  })

  it('generates valid permutation and bit neighbourhoods', () => {
    fc.assert(
      fc.property(fc.integer({ min: 2, max: 7 }), (n) => {
        const perm = Array.from({ length: n }, (_, i) => i)
        const sorted = (p: readonly number[]): number[] => [...p].sort((a, b) => a - b)
        for (const move of ['swap', 'two-opt', 'insert'] as const) {
          const ns = permutationNeighbours(perm, move)
          for (const q of ns) expect(sorted(q)).toEqual(perm)
          expect(new Set(ns.map((q) => q.join())).size).toBe(ns.length)
          expect(ns.some((q) => q.join() === perm.join())).toBe(false)
        }
        expect(permutationNeighbours(perm, 'swap').length).toBe((n * (n - 1)) / 2)
        expect(bitFlipNeighbours(perm.map(() => 0)).length).toBe(n)
      }),
    )
  })

  it('searches a configuration space', () => {
    const space = dict({ a: int(0, 20), b: int(0, 20) })
    const f = (v: unknown): number => {
      const { a, b } = v as { a: number; b: number }
      return -((a - 13) ** 2) - (b - 4) ** 2
    }
    const p = spaceProblem(space, f)
    const r = randomRestartHillClimbing({ ...p, isGoal: (v) => f(v) === 0 }, { restarts: 5, seed: 4 })
    expect(r.state).toEqual({ a: 13, b: 4 })
    expect(p.random?.(key(0))).toBeDefined()
  })
})

describe('a state whose value is not a number', () => {
  // States 0 to 9, worth their own number except 1, 4 and 7, which have no value. Moves go one back, or one or two on.
  const neighbours = (x: number): number[] => [x - 1, x + 1, x + 2].filter((y) => y >= 0 && y <= 9)
  const holes = (x: number): number => (x % 3 === 1 ? Number.NaN : x)
  const line = { initial: 0, random: () => 0, neighbours, value: holes }
  const none = { ...line, value: (): number => Number.NaN }
  const searches = [
    ['steepest', (p: typeof line, tracer: ReturnType<typeof recorder>) => hillClimbing(p, { tracer })],
    [
      'first-choice',
      (p: typeof line, tracer: ReturnType<typeof recorder>) => hillClimbing(p, { variant: 'first-choice', tracer }),
    ],
    [
      'stochastic',
      (p: typeof line, tracer: ReturnType<typeof recorder>) => hillClimbing(p, { variant: 'stochastic', tracer }),
    ],
    [
      'annealing',
      (p: typeof line, tracer: ReturnType<typeof recorder>) =>
        simulatedAnnealing(p, { schedule: geometricSchedule(1, 0.99, 1e-3), maxIterations: 2000, tracer }),
    ],
    ['tabu', (p: typeof line, tracer: ReturnType<typeof recorder>) => tabuSearch(p, { maxIterations: 50, tracer })],
    [
      'late acceptance',
      (p: typeof line, tracer: ReturnType<typeof recorder>) =>
        lateAcceptance(p, { length: 5, maxIterations: 200, tracer }),
    ],
    [
      'beam',
      (p: typeof line, tracer: ReturnType<typeof recorder>) => localBeamSearch(p, { k: 2, maxIterations: 50, tracer }),
    ],
    [
      'random restarts',
      (p: typeof line, tracer: ReturnType<typeof recorder>) =>
        randomRestartHillClimbing(p, { restarts: 3, maxIterations: 50, tracer }),
    ],
  ] as const

  it.each(searches)('%s: is passed over, counted and said in the end reason', (_name, search) => {
    const rec = recorder()
    const r = search(line, rec)
    expect([r.state, r.value]).toEqual([9, 9])
    expect(r.tally.nan).toBeGreaterThan(0)
    expect(r.tally.succeeded).toBeGreaterThan(0)
    const end = endOf(rec)
    expect(end).not.toMatchObject({ status: 'diverged' })
    expect(end?.type === 'end' ? end.reason : '').toContain('gave a value that is not a number')
  })

  it.each(searches)('%s: ends diverged when no state has a value', (_name, search) => {
    const rec = recorder()
    const r = search(none, rec)
    expect(r.tally.succeeded).toBe(0)
    expect(endOf(rec)).toMatchObject({
      status: 'diverged',
      reason: `no candidate gave a number (${r.tally.nan} tried)`,
    })
  })

  it('does not stop a beam search with a goal from reaching it', () => {
    const rec = recorder()
    const goal = { ...none, neighbours: (x: number) => [x + 1], isGoal: (x: number) => x === 5 }
    const r = localBeamSearch(goal, { k: 2, maxIterations: 50, tracer: rec })
    expect([r.status, r.state, r.tally.succeeded]).toEqual(['goal', 5, 0])
    expect(endOf(rec)).toMatchObject({ status: 'converged' })
    const stochastic = localBeamSearch(goal, { k: 2, stochastic: true, maxIterations: 50 })
    expect([stochastic.status, stochastic.state]).toEqual(['goal', 5])
  })

  it('keeps one with no value after every numbered one in a beam search with a goal', () => {
    // From 0, state 10 is worth 1 and leads nowhere; state 1 has no value and leads to the goal.
    const fork = {
      random: () => 0,
      neighbours: (x: number): number[] => (x === 0 ? [1, 10] : x === 1 ? [2] : []),
      value: (x: number): number => (x === 1 ? Number.NaN : x === 10 ? 1 : 0),
      isGoal: (x: number) => x === 2,
    }
    expect(localBeamSearch(fork, { k: 1 }).state).toBe(10)
    expect(localBeamSearch(fork, { k: 2 }).state).toBe(2)
  })
})

describe('a schedule that runs out', () => {
  const far = {
    initial: 0,
    neighbours: (x: number) => [x - 1, x + 1],
    value: (x: number) => -Math.abs(x - 300),
  }

  it.each([
    ['exponential', exponentialSchedule()],
    ['geometric', geometricSchedule(2, 0.9)],
    ['logarithmic', logarithmicSchedule(2, 50)],
  ])('%s: ends the run completed, a count reached and no test met', (_name, schedule) => {
    const rec = recorder()
    const r = simulatedAnnealing(far, { schedule, maxIterations: 1000, tracer: rec, seed: 1 })
    expect(r.status).toBe('frozen')
    expect(endOf(rec)).toMatchObject({ status: 'completed', reason: 'the temperature reached zero' })
  })

  it('does not call a temperature that is not a number a count reached', () => {
    const rec = recorder()
    simulatedAnnealing(far, { schedule: () => Number.NaN, tracer: rec })
    expect(endOf(rec)).toMatchObject({ status: 'diverged', reason: 'the temperature is not a number' })
  })
})
