/** A fit of one call has a session of one step: the step is the fit, and the session gives what `fit` gives. */

import { describe, expect, it } from 'vitest'
import { pcr } from '../../decomposition/index.ts'
import { randomUnderSampler, standardScaler } from '../../learn/preprocessing/index.ts'
import { key, normal } from '../../random/index.ts'
import { toArray, toFlat } from '../../tensor/index.ts'

const x = toArray(normal(key(1), [30, 3])) as number[][]
const y = x.map(([a = 0, b = 0]) => a - b)
const data = { x, y }
const classes = { x, y: x.map(([a = 0]) => (a > 0.8 ? 1 : 0)) }

describe('the session of a one-call fit', () => {
  it('has one step, the fit, and ends with the status and parameters of fit', () => {
    const s = pcr({ nComponents: 2 }).session(data, { key: key(3) })
    expect(s.method.oneCall).toBe(true)
    expect(s.t).toBe(0)
    s.advance()
    const fitted = pcr({ nComponents: 2 }).fit(data, { key: key(3) })
    expect(s.t).toBe(1)
    expect(s.status).toBe(fitted.run.events.at(-1)?.type === 'end' ? 'completed' : undefined)
    expect(s.fittedAt(1).params).toEqual(fitted.params)
    expect(toFlat(s.fittedAt(1).predict(x))).toEqual(toFlat(fitted.predict(x)))
  })

  it('has no model before the fit', () => {
    const s = standardScaler().session(data)
    expect(() => s.fittedAt(0)).toThrow(/no model before the fit/)
  })

  it('seeks and forks at step 0: a fork refits to the same model', () => {
    const s = standardScaler().session(data, { mode: 'eager' })
    const fork = s.fork(0)
    fork.advance()
    expect(fork.fittedAt(1).params).toEqual(s.fittedAt(1).params)
    expect(s.stateAt(0).params).toBeNull()
  })

  it('holds the fit run under its one step, and writes no probe before the fit', () => {
    const s = standardScaler().session(data, { mode: 'eager', logs: 'all' })
    const events = s.run().events
    const runs = events.filter((e) => e.type === 'run')
    expect(runs.length).toBeGreaterThan(1)
    const embedded = events.filter((e) => e.type === 'tensor' && e.name === 'model/embedding')
    expect(embedded.map((e) => (e as { readonly step: number }).step)).toEqual([1])
  })

  it('is open to a resampler: its one step is fitResample', () => {
    const r = randomUnderSampler()
    const s = r.session(classes, { key: key(4), mode: 'eager' })
    const once = r.fitResample(classes, { key: key(4) })
    expect(s.t).toBe(1)
    expect(toFlat(s.fittedAt(1).y)).toEqual(toFlat(once.y))
    expect(Array.from(s.fittedAt(1).indices)).toEqual(Array.from(once.indices))
  })
})
