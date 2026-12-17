import { describe, expect, it } from 'vitest'
import { runAlgorithm } from '../trace/index.ts'
import { bimatrixGame, nashConv, normalFormGame, rockPaperScissors, solveZeroSum } from './normal-form/index.ts'
import { psro, psroAlgorithm } from './psro.ts'

// A symmetric zero-sum game on 6 strategies with a skew-symmetric payoff matrix of mixed signs.
const skew = (() => {
  const f = (i: number, j: number): number => ((i + 2) * (j + 3)) % 7
  const rows: number[][] = []
  for (let i = 0; i < 6; i++) {
    const row: number[] = []
    for (let j = 0; j < 6; j++) row.push(f(i, j) - f(j, i))
    rows.push(row)
  }
  return rows
})()

const never = Number.NEGATIVE_INFINITY
// Rock, paper, scissors and a fourth action that neither seat may take.
const forbidding = () =>
  normalFormGame([
    [
      [0, -1, 1, 1],
      [1, 0, -1, 1],
      [-1, 1, 0, 1],
      [never, never, never, never],
    ],
    [
      [0, 1, -1, never],
      [-1, 0, 1, never],
      [1, -1, 0, never],
      [1, 1, 1, never],
    ],
  ])

describe('psro', () => {
  it('reaches the equilibrium of a game with a forbidden action', () => {
    const r = runAlgorithm(psroAlgorithm(forbidding()), { maxSteps: 20 })
    expect([r.status, r.state.population]).toEqual(['converged', [0, 1, 2]])
    for (const [a, p] of r.state.strategy.entries()) expect(p).toBeCloseTo(a < 3 ? 1 / 3 : 0, 8)
  })

  it('ends diverged, without throwing, when the meta-game it has to solve holds an infinite payoff', () => {
    // Action 1 is the best response to 0, and 0 against 1 is forbidden.
    const game = normalFormGame([
      [
        [0, never],
        [1, 0],
      ],
      [
        [0, 1],
        [never, 0],
      ],
    ])
    const r = runAlgorithm(psroAlgorithm(game), { maxSteps: 20 })
    expect([r.status, r.state.population, r.state.mixture]).toEqual(['diverged', [0, 1], [1, 0]])
    const uniform = runAlgorithm(psroAlgorithm(game, { metaSolver: 'uniform' }), { maxSteps: 20 })
    expect([uniform.status, uniform.state.population]).toEqual(['converged', [0, 1]])
  })

  it('adds the response to the mixture each round: rock, then paper, then scissors, ending at the uniform equilibrium', () => {
    const states = [
      ...(function* () {
        const a = psroAlgorithm(rockPaperScissors())
        let s = a.init(undefined as never)
        yield s
        for (let i = 0; i < 3; i++) {
          s = a.step(s, { key: undefined as never, t: i } as never)
          yield s
        }
      })(),
    ]
    expect(states.map((s) => s.population)).toEqual([[0], [0, 1], [0, 1, 2], [0, 1, 2]])
    // With paper beating rock the meta-game {rock, paper} is solved by paper alone.
    expect(states[1]?.mixture).toEqual([0, 1])
    for (const p of states[2]?.mixture ?? []) expect(p).toBeCloseTo(1 / 3, 8)
    // The third response (to the uniform mixture) is a tie that the first best response resolves to rock, already a member.
    expect(states[3]?.added).toBe(false)
  })

  it('stops by itself at an equilibrium and reports its NashConv', () => {
    const r = psro(rockPaperScissors(), { iterations: 50 })
    expect(r.population).toEqual([0, 1, 2])
    expect(r.t).toBe(3)
    expect(r.nashConv).toBeLessThan(1e-8)
    const { state } = runAlgorithm(psroAlgorithm(rockPaperScissors()), { maxSteps: 50 })
    expect(state.t).toBe(3)
  })

  it('finds an equilibrium of a larger symmetric zero-sum game in no more rounds than it has strategies', () => {
    const game = bimatrixGame(skew)
    const r = psro(game, { initial: [2], iterations: 30 })
    expect(r.population.length).toBeLessThanOrEqual(6)
    expect(r.nashConv).toBeLessThan(1e-7)
    // The game's value is 0 (skew-symmetric), reached by the mixture played against itself.
    const value = solveZeroSum(skew).value
    expect(value).toBeCloseTo(0, 8)
    expect(nashConv(game, [r.strategy, r.strategy])).toBeLessThan(1e-7)
  })

  it('has the restricted payoffs of the population in its meta-game', () => {
    const r = psro(rockPaperScissors(), { iterations: 2 })
    expect(r.meta).toEqual([
      [0, -1, 1],
      [1, 0, -1],
      [-1, 1, 0],
    ])
  })

  it('takes the mixture from the meta-solver chosen: uniform, latest or a function that sees the meta-game', () => {
    // Uniform over {rock, paper} is answered by paper, already a member: the run stops with the half-half mixture.
    const uniform = psro(rockPaperScissors(), { metaSolver: 'uniform', iterations: 5 })
    expect(uniform.population).toEqual([0, 1])
    expect(uniform.mixture).toEqual([0.5, 0.5])
    expect(uniform.t).toBe(2)
    const latest = psro(rockPaperScissors(), { metaSolver: 'latest', iterations: 2 })
    expect(latest.mixture).toEqual([0, 0, 1])
    // Iterated best response cycles: rock, paper, scissors and then rock again, already a member.
    expect(psro(rockPaperScissors(), { metaSolver: 'latest', iterations: 10 }).t).toBe(3)
    const seen: number[][][] = []
    const custom = psro(rockPaperScissors(), {
      iterations: 2,
      metaSolver: (payoffs) => {
        seen.push(payoffs)
        return payoffs.map((_, i) => (i === 0 ? 1 : 0))
      },
    })
    // Always playing rock is answered by paper twice: the second answer is a member and the run ends.
    expect(seen.map((m) => m.length)).toEqual([1, 2])
    expect(custom.mixture).toEqual([1, 0])
    expect(seen[1]).toEqual([
      [0, -1],
      [1, 0],
    ])
  })

  it('adds what the oracle returns, and stops when it returns a member', () => {
    const answers = [2, 1, 1]
    let call = 0
    const seenMixtures: number[][] = []
    const r = psro(rockPaperScissors(), {
      iterations: 10,
      oracle: (_, mixture) => {
        seenMixtures.push(mixture)
        return answers[call++] ?? 0
      },
    })
    expect(r.population).toEqual([0, 2, 1])
    expect(r.t).toBe(3)
    // The oracle is shown the mixture over actions: all rock at the start.
    expect(seenMixtures[0]).toEqual([1, 0, 0])
  })

  it('runs as an algorithm for a given number of steps', () => {
    const { state } = runAlgorithm(psroAlgorithm(rockPaperScissors()), { maxSteps: 1 })
    expect(state.population).toEqual([0, 1])
  })

  it('refuses games and options it cannot run', () => {
    expect(() => psroAlgorithm(normalFormGame([[[0, 1]], [[1, 0]]]))).toThrow(/same number of actions/)
    expect(() => psroAlgorithm(rockPaperScissors(), { initial: [] })).toThrow(/initial population/)
    expect(() => psroAlgorithm(rockPaperScissors(), { initial: [3] })).toThrow(/actions in 0 ... 2/)
    expect(() => psro(rockPaperScissors(), { metaSolver: () => [1] })).toThrow(/must return 2 non-negative weights/)
    expect(() => psro(rockPaperScissors(), { metaSolver: () => [0.5] })).toThrow(/summing to 1/)
    expect(() => psro(rockPaperScissors(), { oracle: () => 7 })).toThrow(/not an action in 0 ... 2/)
  })
})
