import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../../testing/golden.ts'
import { type SkillMatch, trueskillThroughTime } from '../index.ts'

const fixture = loadFixture('message_passing/trueskill')

describe('TrueSkill through time against the trueskillthroughtime package', () => {
  for (const c of fixture.cases) {
    it(c.name, () => {
      const matches = c.inputs[0] as SkillMatch[]
      const prior = c.params['prior'] as [number, number][] | undefined
      const h = trueskillThroughTime(matches, {
        gamma: Number(c.params['gamma']),
        drawProbability: Number(c.params['drawProbability']),
        ...(prior === undefined ? {} : { prior: prior.map(([mean, sd]) => ({ mean, sd })) }),
        tol: 1e-10,
        maxSweeps: 500,
      })
      expect(h.status).toBe('converged')
      for (const [player, time, mean, sd] of c.output as [number, number, number, number][]) {
        // Without drift a player has one skill for all periods: the latest one at or before the time.
        const mine = (h.curves[player] ?? []).filter((s) => s.time <= time).at(-1)
        expect(mine, `player ${player} at ${time}`).toBeDefined()
        const close = (got: number, want: number): boolean => Math.abs(got - want) <= c.atol + c.rtol * Math.abs(want)
        expect(
          close(mine?.mean ?? Number.NaN, mean),
          `${c.name}: mean of ${player} at ${time}: ${mine?.mean} vs ${mean}`,
        ).toBe(true)
        expect(close(mine?.sd ?? Number.NaN, sd), `${c.name}: sd of ${player} at ${time}: ${mine?.sd} vs ${sd}`).toBe(
          true,
        )
      }
    })
  }
})
