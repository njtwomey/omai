/**
 * A state that leaves the finite numbers ends the run `diverged` (observability audit D-F01, D-B1): the algorithms whose
 * `done` was a step count ended `completed` or `converged` with NaN on the tape. The failure fixtures are the rows of the
 * observability table of the domain; the healthy rows of the same methods end as they did.
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-dynamics-cases.ts'
import { OmaiError } from '../base/index.ts'
import { type EndEvent, type RunStatus, recorder, runAlgorithm, session } from '../trace/index.ts'
import { binarySegmentationAlgorithm, peltAlgorithm } from './filtering/index.ts'

const row = (id: string): (typeof cases)[number] => {
  const found = cases.find((c) => c.id === id)
  if (found === undefined) throw new Error(`no case ${id}`)
  return found
}

// The method, the step at which its state first left the finite numbers, and how its healthy row ends.
const methods = [
  ['flowAlgorithm', 14, 'completed'],
  ['lightRayAlgorithm', 1, 'completed'],
  ['nBodyAlgorithm', 1, 'completed'],
  ['restrictedThreeBodyAlgorithm', 1, 'completed'],
  ['kuramotoAlgorithm', 0, 'completed'],
  ['mracAlgorithm', 3, 'completed'],
  ['rlsAlgorithm', 2, 'completed'],
  ['heatFemAlgorithm', 0, 'completed'],
  ['pidLoopAlgorithm', 2, 'completed'],
  ['bootstrapParticleAlgorithm', 1, 'completed'],
  ['auxiliaryParticleAlgorithm', 1, 'completed'],
  ['peltAlgorithm', 2, 'completed'],
  ['bocpdAlgorithm', 3, 'completed'],
  ['binarySegmentationAlgorithm', 0, 'completed'],
] as const satisfies readonly (readonly [string, number, RunStatus])[]

describe('a state that leaves the finite numbers ends the run diverged', () => {
  it.each(methods)('%s ends at step %i, and its healthy row is untouched', (id, at, healthy) => {
    const c = row(id)
    const failure = c.failure?.make()
    if (failure === undefined) throw new Error(`${id} has no failure fixture`)
    const rec = recorder()
    const result = runAlgorithm(failure, { maxSteps: c.steps, seed: 0, tracer: rec })
    expect(result.status).toBe('diverged')
    expect(result.steps).toBe(at)
    const end = rec.run().events.at(-1) as EndEvent
    expect(end).toMatchObject({ type: 'end', status: 'diverged', steps: at, reason: 'objective or state not finite' })
    // With no tracer the run ends the same way.
    expect(runAlgorithm(c.failure?.make() ?? failure, { maxSteps: c.steps, seed: 0 })).toMatchObject({
      status: 'diverged',
      steps: at,
    })
    // The healthy row of the same method runs to its own end.
    const subject = c.subject
    if (subject.type === 'algorithm')
      expect(runAlgorithm(subject.make(), { maxSteps: c.steps, seed: 0 }).status).toBe(healthy)
    else if (subject.type === 'method') {
      const options = {
        mode: 'eager' as const,
        steps: c.steps,
        seed: 0,
        ...(subject.config === undefined ? {} : { config: subject.config }),
      }
      expect(session(subject.make(), options).status).toBe(healthy)
    } else throw new Error(`${id}: unexpected subject`)
  })

  it('a captured light ray still ends completed, its own end', () => {
    const c = row('lightRayAlgorithm:captured')
    const subject = c.subject
    if (subject.type !== 'method') throw new Error('the captured ray is a method row')
    const options = { mode: 'eager' as const, steps: c.steps, seed: 0 }
    expect(session(subject.make(), options).status).toBe('completed')
  })
})

describe('a series that is not finite is refused by the changepoint searches', () => {
  const code = (f: () => unknown): string => {
    try {
      f()
    } catch (e) {
      return e instanceof OmaiError ? e.code : 'another error'
    }
    return 'no error'
  }

  it('throws OmaiError value before any run, for NaN and for an infinity', () => {
    expect(code(() => peltAlgorithm([0, 0, Number.NaN, 5, 5, 5], 1))).toBe('value')
    expect(code(() => binarySegmentationAlgorithm([0, 0, Number.NaN, 5, 5, 5], { changepoints: 1 }))).toBe('value')
    expect(code(() => peltAlgorithm([0, 0, Number.POSITIVE_INFINITY, 5], 1))).toBe('value')
    expect(code(() => binarySegmentationAlgorithm([0, Number.NEGATIVE_INFINITY, 5, 5], { changepoints: 1 }))).toBe(
      'value',
    )
  })

  it('still segments a finite series', () => {
    const y = [0, 0, 0, 0, 5, 5, 5, 5]
    expect(runAlgorithm(peltAlgorithm(y, 1), { maxSteps: 20 })).toMatchObject({ status: 'completed' })
    expect(runAlgorithm(binarySegmentationAlgorithm(y, { changepoints: 1 }), { maxSteps: 20 }).state.bkps).toEqual([
      4, 8,
    ])
  })
})
