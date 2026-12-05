import { describe, expect, it } from 'vitest'
import { trueskillUpdate } from '../../pgm/index.ts'
import { iterate, recorder, runAlgorithm } from '../../trace/index.ts'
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

describe('the schedule and the stepped run of a history', () => {
  // The schedule, every state of the stepped run, its tape and the fit: the skills are recomputed only where a step moved them, the verdict
  // is taken once per step, the blocks are grouped by time and the skills by player in one pass.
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
  const playersOf = (m: SkillMatch): number[] => m.teams.flat() as number[]

  it.each([
    ['timed, with drift', timed, { gamma: 0.5 }],
    ['mixed, with draws', mixed, { drawProbability: 0.1 }],
    ['shuffled', shuffled, {}],
    ['shuffled, no drift', shuffled, { gamma: 0 }],
  ] as const)(
    '%s: one skill for each player and period in which they play, and a forward pass followed by its reverse',
    (_name, matches, options) => {
      const h = trueskillThroughTimeGraph(matches, options as SkillHistoryOptions)
      const timeOf = (m: SkillMatch, i: number): number => m.time ?? i
      const pairs = new Set(matches.flatMap((m, i) => playersOf(m).map((p) => `${p}@${timeOf(m, i)}`)))
      // Without drift a player is one skill for all time.
      const wanted =
        (options as SkillHistoryOptions).gamma === 0 ? new Set(matches.flatMap(playersOf)).size : pairs.size
      expect(h.skills.length).toBe(wanted)
      if ((options as SkillHistoryOptions).gamma !== 0)
        expect(new Set(h.skills.map((s) => `${s.player}@${s.time}`))).toEqual(pairs)
      // The backward pass holds the same blocks as the forward pass, its matches in the reverse order.
      expect(h.blocks.length).toBe(2 * h.forward)
      const text = (bs: typeof h.blocks): string[] => bs.map((b) => JSON.stringify(b)).sort()
      expect(text(h.blocks.slice(h.forward))).toEqual(text(h.blocks.slice(0, h.forward)))
      const matchesOf = (bs: typeof h.blocks): number[] => bs.filter((b) => b.kind === 'match').map((b) => b.match)
      expect(matchesOf(h.blocks.slice(h.forward))).toEqual(matchesOf(h.blocks.slice(0, h.forward)).reverse())
      // Every match is in the forward pass once, in time order, and every skill has its link.
      const forward = h.blocks.slice(0, h.forward)
      const inForward = forward.filter((b) => b.kind === 'match').map((b) => b.match)
      expect([...inForward].sort((a, b) => a - b)).toEqual(matches.map((_, i) => i))
      const times = forward.map((b) => b.time)
      for (let i = 1; i < times.length; i++) expect(times[i] as number).toBeGreaterThanOrEqual(times[i - 1] as number)
      // The order of the sweep visits the factors of the blocks, and each entry says which block it belongs to.
      expect(new Set(h.order.map((o) => o[0]))).toEqual(new Set(h.blocks.flatMap((b) => b.factors)))
      expect(h.blockOf.length).toBe(h.order.length)
      for (const [i, b] of h.blockOf.entries()) {
        expect(b).toBeGreaterThanOrEqual(0)
        expect(b).toBeLessThan(h.blocks.length)
        if (i > 0) expect(b).toBeGreaterThanOrEqual(h.blockOf[i - 1] as number)
        expect(h.blocks[b]?.factors).toContain(h.order[i]?.[0])
      }
    },
  )

  it('every state of a stepped run keeps the skills finite and inside the prior, and the changes settle', () => {
    for (const [matches, options, steps] of [
      [timed, { gamma: 0.5, tol: 1e-10 }, 5000],
      [mixed, { drawProbability: 0.1, tol: 1e-8 }, 1500],
      [shuffled, { tol: 1e-8 }, 1500],
    ] as const) {
      const alg = trueskillThroughTimeAlgorithm(matches, options)
      const states: SkillHistoryState[] = Array.from(iterate(alg, { maxSteps: steps }), (s) => s.state)
      for (const [t, s] of states.entries()) {
        for (const skill of s.skills) {
          if (t === 0) continue
          // A skill not yet reached by the forward pass is still flat: no mean and no spread yet.
          if (!Number.isFinite(skill.sd)) continue
          expect(Number.isFinite(skill.mean)).toBe(true)
          expect(skill.sd).toBeGreaterThan(0)
          expect(skill.sd).toBeLessThanOrEqual(25 / 3 + 1e-9)
        }
      }
      const sweeps = states.filter((s) => s.position === alg.history.blocks.length - 1).map((s) => s.change)
      expect(sweeps.length).toBeGreaterThan(2)
      expect(sweeps.at(-1) as number).toBeLessThan(sweeps[0] as number)
    }
  })

  it('the stepped run records its tape, one event or more for every step, and ends as asked', () => {
    const rec = recorder()
    const r = runAlgorithm(trueskillThroughTimeAlgorithm(mixed, { drawProbability: 0.1, tol: 1e-8 }), {
      maxSteps: 300,
      tracer: rec,
    })
    expect(r.steps).toBeGreaterThan(0)
    expect(r.steps).toBeLessThanOrEqual(300)
    expect(rec.events.length).toBeGreaterThanOrEqual(r.steps)
    expect(['converged', 'completed']).toContain(r.status)
  })

  it('without drift one player is one skill: the same mean and spread in every period, and players that never play stay at the prior', () => {
    const fit = trueskillThroughTime(shuffled, { gamma: 0, players: 9, tol: 1e-10 })
    const byPlayer = new Map<number, { mean: number; sd: number }[]>()
    for (const s of fit.skills) byPlayer.set(s.player, [...(byPlayer.get(s.player) ?? []), s])
    for (const [p, list] of byPlayer.entries())
      for (const s of list) {
        expect(s.mean, `player ${p}`).toBeCloseTo((list[0] as { mean: number }).mean, 6)
        expect(s.sd).toBeCloseTo((list[0] as { sd: number }).sd, 6)
      }
    expect(fit.curves.length).toBe(9)
    expect(byPlayer.size).toBe(7)
  })

  it('the fit is a fixed point: asking for a tighter tolerance moves no skill', () => {
    for (const [matches, options] of [
      [mixed, { drawProbability: 0.1 }],
      [shuffled, {}],
    ] as const) {
      const loose = trueskillThroughTime(matches, { ...options, tol: 1e-8 })
      const tight = trueskillThroughTime(matches, { ...options, tol: 1e-11 })
      for (const [i, s] of loose.skills.entries()) {
        expect(s.mean).toBeCloseTo(tight.skills[i]?.mean ?? Number.NaN, 5)
        expect(s.sd).toBeCloseTo(tight.skills[i]?.sd ?? Number.NaN, 5)
      }
    }
  })

  it('a player who only wins is rated above the players they beat', () => {
    const fit = trueskillThroughTime([{ teams: [0, 1] }, { teams: [0, 2] }, { teams: [0, 3] }, { teams: [1, 2] }], {
      gamma: 0,
    })
    const mean = (p: number): number => fit.skills.find((s) => s.player === p)?.mean ?? Number.NaN
    expect(mean(0)).toBeGreaterThan(mean(1))
    expect(mean(1)).toBeGreaterThan(mean(2))
    expect(mean(0)).toBeGreaterThan(mean(3))
  })
})
