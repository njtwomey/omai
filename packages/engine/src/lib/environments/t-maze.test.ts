// The T-maze's truths: what a policy that remembers the sign earns, what one that cannot earns, and that nothing but the
// first observation tells the two signs apart.

import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { evaluatePolicy, type MemoryPolicy, make, runEpisode } from '../rl/index.ts'
import { makeTMaze, tMaze, tMazeActionMask } from './t-maze.ts'

const remembering: MemoryPolicy<readonly number[], number, number> = {
  start: () => -1,
  step: (arm, o) => {
    const sign = o[0] === 1 ? 0 : o[1] === 1 ? 2 : arm
    return { action: o[3] === 1 ? sign : 1, memory: sign }
  },
}

describe('TMaze-v0', () => {
  it('pays 4 to a policy that remembers the sign, at every length', () => {
    for (const length of [1, 4, 9]) {
      const ev = evaluatePolicy(make(tMaze, { length }), remembering, { episodes: 20, seed: 3 })
      expect(ev.returns).toEqual(Array(20).fill(4))
      expect(ev.lengths).toEqual(Array(20).fill(length + 1))
    }
  })

  it('averages 1.95 for one that can only walk on and pick an arm', () => {
    const ev = evaluatePolicy(make(tMaze), (o: readonly number[]) => (o[3] === 1 ? 0 : 1), { episodes: 2000, seed: 3 })
    expect(ev.meanReturn).toBeGreaterThan(1.8)
    expect(ev.meanReturn).toBeLessThan(2.1)
  })

  it('shows the same after the first step whichever arm pays', () => {
    const env = makeTMaze({ length: 3 })
    const signs = new Set<string>()
    const rest = new Set<string>()
    for (let seed = 0; seed < 8; seed++) {
      const episode = runEpisode(env, () => 1, key(seed), { maxSteps: 3 })
      signs.add(JSON.stringify(episode.observations[0]))
      rest.add(JSON.stringify(episode.observations.slice(1)))
    }
    expect(signs.size).toBe(2)
    expect(rest.size).toBe(1)
  })

  it('gives as its mask the moves that change the cell, and charges the others', () => {
    const env = makeTMaze({ length: 2 })
    let s = env.reset(key(0))
    for (const action of [1, 1]) {
      const mask = tMazeActionMask(s.observation)
      expect(s.info?.['actionMask']).toEqual(mask)
      for (const a of [0, 1, 2, 3]) {
        const next = env.step(s.state, a, key(1))
        expect(next.state === s.state).toBe(mask[a] === 0)
        if (mask[a] === 0) expect(next.reward).toBe(-0.1)
      }
      s = env.step(s.state, action, key(1))
    }
    expect(tMazeActionMask(s.observation)).toEqual([1, 0, 1, 1])
    expect(() => makeTMaze({ length: 0 })).toThrow(/positive integer/)
  })
})
