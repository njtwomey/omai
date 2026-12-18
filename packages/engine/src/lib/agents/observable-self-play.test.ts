/**
 * The channels of a learner in the self-play loops: recorded at the learner's own steps, and nothing they compute
 * changes with them on.
 */

import { describe, expect, it } from 'vitest'
import { takeAway } from '../../testing/rl.ts'
import { kuhnPoker } from '../environments/index.ts'
import { discrete } from '../space/index.ts'
import { toFlat } from '../tensor/index.ts'
import { recorder } from '../trace/index.ts'
import { fictitiousSelfPlay, selfPlay } from './multi-agent.ts'
import { qLearning } from './tabular.ts'

const piles = () => takeAway(4)
const seat = { observationSpace: discrete(5), actionSpace: discrete(2) }
const upTo = (n: number) => Array.from({ length: n }, (_, i) => i + 1)
const fsp = { hidden: [8], averageHidden: [8], episodes: 40, learningStarts: 8, batchSize: 4, eta: 0.5, seed: 1 }

describe('self-play with a learner that has channels on', () => {
  const run = { generations: 3, stepsPerGeneration: 30, seed: 2 }
  const learner = qLearning(seat, { epsilon: 0.3 })
  const off = selfPlay(piles(), learner, run)
  const on = selfPlay(piles(), learner.withObservables({ learn: 'all', act: 'all' }), run)

  it('plays and learns as it does without them', () => {
    expect([on.learner, on.pool, on.state]).toEqual([off.learner, off.pool, off.state])
    expect(off.observed).toEqual({})
  })

  it('gives a series over every generation at the steps of the learner', () => {
    expect(toFlat(on.observed['learn/td-error'].steps)).toEqual(upTo(90))
    expect(toFlat(on.observed['act/explored'].steps)).toEqual(upTo(90))
    expect(toFlat(on.observed['learn/td-error'].values).at(-1)).toBe(on.learner.tdError)
    const table = on.observed['learn/q-values'].values.at(-1)
    expect(table === undefined ? [] : toFlat(table)).toEqual(Array.from(on.learner.Q))
  })

  it('keeps the channels beside the tape of a run without them', () => {
    const tapes = [learner, learner.withObservables({ learn: 'all', act: 'all' })].map((of) => {
      const tape = recorder()
      selfPlay(piles(), of, { ...run, tracer: tape })
      return tape.events.filter((e) => e.type === 'metric' && !e.name.includes('/'))
    })
    expect(tapes[1]).toEqual(tapes[0])
  })
})

describe('fictitious self-play with its best responses observed', () => {
  const off = fictitiousSelfPlay(kuhnPoker.create(), fsp)
  const on = fictitiousSelfPlay(kuhnPoker.create(), {
    ...fsp,
    observe: { learn: { 'learn/loss': true, 'learn/epsilon': true }, act: { 'act/values': true } },
  })

  it('trains as it does unobserved', () => {
    expect([on.state.players, on.state.returns]).toEqual([off.state.players, off.state.returns])
    expect('observed' in off).toBe(false)
  })

  it('gives each player its series at its own steps', () => {
    for (const player of ['player_0', 'player_1']) {
      const observed = on.observed[player]
      const learnt = on.state.players[player]?.br
      if (observed === undefined || learnt === undefined) throw new Error('no player')
      expect(toFlat(observed['learn/loss'].steps)).toEqual(upTo(learnt.steps))
      expect(toFlat(observed['learn/loss'].values).at(-1)).toBe(learnt.loss)
      // The average policy makes the other decisions.
      const decided = toFlat(observed['act/values'].steps)
      expect(decided.length).toBeGreaterThan(0)
      expect(decided.length).toBeLessThan(learnt.steps)
      expect(decided).toEqual([...new Set(decided)].sort((a, b) => a - b))
    }
  })
})
