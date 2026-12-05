import { describe, expect, it } from 'vitest'
import { bitExact, hashOf, tapePin, trajectoryPin } from '../../../testing/pins.ts'
import { trueskillUpdate } from '../../pgm/index.ts'
import { iterate, runAlgorithm } from '../../trace/index.ts'
import {
  type SkillHistoryOptions,
  type SkillHistoryState,
  type SkillMatch,
  trueskillThroughTime,
  trueskillThroughTimeAlgorithm,
  trueskillThroughTimeGraph,
} from '../index.ts'

describe('trueskillThroughTime', () => {
  it('reproduces the TrueSkill update for one match (EP is exact for two sides)', () => {
    const prior = { mean: 25, sd: 25 / 3 }
    const beta = 25 / 6
    const h = trueskillThroughTime([{ teams: [0, 1] }], { prior, beta, tol: 1e-12 })
    const [[w], [l]] = trueskillUpdate([{ mu: 25, sigma: 25 / 3 }], [{ mu: 25, sigma: 25 / 3 }], false, {
      beta,
      tau: 0,
      drawProbability: 0,
    })
    expect(h.skills[0]?.mean).toBeCloseTo(w?.mu ?? 0, 9)
    expect(h.skills[0]?.sd).toBeCloseTo(w?.sigma ?? 0, 9)
    expect(h.skills[1]?.mean).toBeCloseTo(l?.mu ?? 0, 9)
  })

  it('reproduces the TrueSkill update of a draw between teams', () => {
    const p = 0.1
    const prior = { mean: 25, sd: 25 / 3 }
    const beta = 25 / 6
    const h = trueskillThroughTime([{ teams: [[0, 1], [2]], scores: [1, 1] }], {
      prior,
      beta,
      drawProbability: p,
      tol: 1e-12,
    })
    const a = { mu: 25, sigma: 25 / 3 }
    const [win, lose] = trueskillUpdate([a, a], [a], true, { beta, tau: 0, drawProbability: p })
    const want = [...win, ...lose]
    for (const [i, s] of h.skills.entries()) {
      expect(s.mean).toBeCloseTo(want[i]?.mu ?? 0, 8)
      expect(s.sd).toBeCloseTo(want[i]?.sigma ?? 0, 8)
    }
  })

  it('gives every player of a cycle of wins the same skill (the TrueSkill Through Time example)', () => {
    // a beats b, b beats c, c beats a, with no drift: N(0, 2.395) for all, as the package's documentation shows.
    const h = trueskillThroughTime([{ teams: [0, 1] }, { teams: [1, 2] }, { teams: [2, 0] }], { gamma: 0 })
    expect(h.status).toBe('converged')
    for (const s of h.skills) {
      expect(Math.abs(s.mean)).toBeLessThan(1e-6)
      expect(s.sd.toFixed(3)).toBe('2.395')
    }
  })

  it('lays out a skill per player and period, joined by drifts', () => {
    const h = trueskillThroughTimeGraph([
      { teams: [0, 1], time: 0 },
      { teams: [0, 2], time: 0 },
      { teams: [1, 2], time: 3 },
    ])
    expect(h.skills.map((s) => [s.player, s.time])).toEqual([
      [0, 0],
      [1, 0],
      [2, 0],
      [1, 3],
      [2, 3],
    ])
    const ops = h.graph.factors.map((f) => f.operator.name)
    expect(ops.filter((o) => o === 'prior')).toHaveLength(3)
    // Two drifts plus one performance per player per match.
    expect(ops.filter((o) => o === 'gaussian')).toHaveLength(2 + 6)
    expect(ops.filter((o) => o === 'greater-than')).toHaveLength(3)
    // The schedule: a forward pass (three priors, two matches, two drifts, one match), then a backward pass.
    expect(h.forward).toBe(8)
    expect(h.blocks).toHaveLength(16)
    expect(h.blocks.slice(8).map((b) => b.kind)).toEqual([
      'match',
      'link',
      'link',
      'match',
      'match',
      'link',
      'link',
      'link',
    ])
  })

  it('steps one match or drift at a time and ends where the whole-sweep fit ends', () => {
    const matches = [
      { teams: [0, 1], time: 1 },
      { teams: [2, 0], time: 2 },
      { teams: [1, 2], time: 2 },
      { teams: [0, 1], time: 4 },
      { teams: [[0, 2], [1]], time: 5 },
    ]
    const options = { gamma: 0.5, tol: 1e-10 }
    const alg = trueskillThroughTimeAlgorithm(matches, options)
    const states: SkillHistoryState[] = Array.from(iterate(alg, { maxSteps: 5000 }), (s) => s.state)
    const last = states.at(-1) as SkillHistoryState
    expect(last.converged).toBe(true)
    const whole = trueskillThroughTime(matches, options)
    for (const [i, s] of last.skills.entries()) {
      expect(s.mean).toBeCloseTo(whole.skills[i]?.mean ?? 0, 7)
      expect(s.sd).toBeCloseTo(whole.skills[i]?.sd ?? 0, 7)
    }
    // The first steps are the forward pass, match by match, then the backward pass.
    const first = states.slice(1, alg.history.blocks.length + 1)
    expect(first.map((s) => s.direction)).toEqual(
      alg.history.blocks.map((_, b) => (b < alg.history.forward ? 'forward' : 'backward')),
    )
    expect(first.filter((s) => s.match >= 0).map((s) => s.match)).toEqual([0, 1, 2, 3, 4, 4, 3, 2, 1, 0])
    // The sweeps settle: the change shrinks from sweep to sweep.
    const changes = states.filter((s) => s.position === alg.history.blocks.length - 1).map((s) => s.change)
    expect(changes.length).toBeGreaterThan(2)
    expect(changes.at(-1) ?? 1).toBeLessThan(changes[0] ?? 0)
  })

  it('refuses a draw without a draw probability and a player out of range', () => {
    expect(() => trueskillThroughTime([{ teams: [0, 1], scores: [1, 1] }])).toThrow()
    expect(() => trueskillThroughTime([{ teams: [0, 3] }], { players: 2 })).toThrow()
    expect(() => trueskillThroughTime([{ teams: [0] }])).toThrow()
  })

  it('runs to the same result through runAlgorithm', () => {
    const matches = [{ teams: [0, 1] }, { teams: [1, 2] }]
    const r = runAlgorithm(trueskillThroughTimeAlgorithm(matches), { maxSteps: 2000 })
    expect(r.status).toBe('converged')
  })
})

// Retaken after erf and ndtr moved to FDLIBM's rational forms (decided last-bit change, 2026-11-28); the comparison with the
// trueskillthroughtime package (the golden test) is independent of the pins and still passes.
describe.skipIf(!bitExact)('TrueSkill through time is pinned bit for bit', () => {
  // The schedule, every state of the stepped run, its tape and the fit, as they were before the speed work (the skills recomputed
  // only where a step moved them, the verdict taken once per step, the blocks grouped by time and the skills by player in one pass).
  const timed: SkillMatch[] = [
    { teams: [0, 1], time: 1 },
    { teams: [2, 0], time: 2 },
    { teams: [1, 2], time: 2 },
    { teams: [0, 1], time: 4 },
    { teams: [[0, 2], [1]], time: 5 },
  ]
  // Untimed, with a three-team match, teams of two and draws.
  const mixed: SkillMatch[] = [
    { teams: [0, 1] },
    { teams: [2, 3] },
    {
      teams: [
        [0, 4],
        [1, 2],
      ],
    },
    { teams: [3, 0], scores: [1, 1] },
    { teams: [1, 4, 2] },
    { teams: [4, 3] },
    { teams: [2, 0], scores: [2, 2] },
    { teams: [1, 3], scores: [0, 2] },
  ]
  // Forty matches over nine times given out of order, several per time, so periods have many blocks and players skip periods.
  const shuffled: SkillMatch[] = Array.from({ length: 40 }, (_, i) => ({
    teams: [i % 7, (3 * i + 1 + (i % 7 === (3 * i + 1) % 7 ? 1 : 0)) % 7],
    time: (5 * i) % 9,
  }))
  const scheduleOf = (matches: readonly SkillMatch[], options: SkillHistoryOptions): string => {
    const h = trueskillThroughTimeGraph(matches, options)
    return hashOf(JSON.stringify([h.skills, h.blocks, h.forward, h.order, h.blockOf]))
  }

  it('the graph and the schedule of a sweep', () => {
    expect(scheduleOf(timed, { gamma: 0.5 })).toBe('23590b4b2fe81fa7')
    expect(scheduleOf(mixed, { drawProbability: 0.1 })).toBe('4bd8ec383aacc77a')
    expect(scheduleOf(shuffled, {})).toBe('d821c0ec789732b2')
    expect(scheduleOf(shuffled, { gamma: 0 })).toBe('dbf8aa8a10ae12ac')
  })

  it('every state of the stepped run', () => {
    expect(trajectoryPin(trueskillThroughTimeAlgorithm(timed, { gamma: 0.5, tol: 1e-10 }), 5000)).toBe(
      '1230 converged 8b4567f958ac3b87',
    )
    expect(trajectoryPin(trueskillThroughTimeAlgorithm(mixed, { drawProbability: 0.1, tol: 1e-8 }), 5000)).toBe(
      '5000 completed 8285896520653c53',
    )
    expect(trajectoryPin(trueskillThroughTimeAlgorithm(shuffled, { tol: 1e-8 }), 3000)).toBe(
      '3000 completed 30d48d35ab57d595',
    )
  })

  it('the tape of the stepped run', () => {
    expect(tapePin(trueskillThroughTimeAlgorithm(mixed, { drawProbability: 0.1, tol: 1e-8 }), 5000)).toBe(
      '5000 completed 4d194bd49792eb3c',
    )
  })

  it('the fit and the learning curves', () => {
    expect(hashOf(JSON.stringify(trueskillThroughTime(mixed, { drawProbability: 0.1, tol: 1e-10 })))).toBe(
      '5bc61578a46302e8',
    )
    expect(hashOf(JSON.stringify(trueskillThroughTime(shuffled, { tol: 1e-10 })))).toBe('85132a28b06626a0')
    expect(hashOf(JSON.stringify(trueskillThroughTime(shuffled, { gamma: 0, players: 9 })))).toBe('8359d49cc08d1918')
  })
})
