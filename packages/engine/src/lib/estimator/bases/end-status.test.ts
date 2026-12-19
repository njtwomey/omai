import { describe, expect, it } from 'vitest'
import { generate } from '../../data/index.ts'
import { moons } from '../../datasets/index.ts'
import { linearModel } from '../../linear/index.ts'
import { key } from '../../random/index.ts'
import type { EndEvent, Run } from '../../trace/index.ts'
import { fitEnd } from './observed.ts'

// The end of a fit's run carries its solver's verdict (decision D3 of the December 2026 review), so the tape and the
// fitted parameters never disagree: converged, completed with the reason it stopped, diverged, or completed for a fit
// of one call with nothing to say.

const data = (() => {
  const d = generate(moons, { knobs: { n: 40, noise: 0.2 }, key: key(0) }).data
  return { x: d.x, y: d.y }
})()

const rootEnd = (run: Run): EndEvent | undefined =>
  run.events.find((e): e is EndEvent => e.type === 'end' && e.runId === run.events[0]?.runId)

const end = (status: EndEvent['status'], reason?: string): EndEvent => ({
  type: 'end',
  runId: 'r/solver#1',
  status,
  steps: 3,
  summary: {},
  ...(reason === undefined ? {} : { reason }),
})

describe('the end of a one-call fit', () => {
  it('is converged when the solver converged, with its reason', () => {
    const fitted = linearModel({ family: 'binomial' }).fit(data)
    expect(fitted.params.converged).toBe(true)
    expect(rootEnd(fitted.run)?.status).toBe('converged')
  })

  it('is completed with the reason the solver stopped when it did not converge', () => {
    const fitted = linearModel({ family: 'binomial', solver: { kind: 'lbfgs' }, maxIterations: 2 }).fit(data)
    expect(fitted.params.converged).toBe(false)
    expect(rootEnd(fitted.run)).toMatchObject({
      status: 'completed',
      reason: 'the solver stopped before it converged: maximum number of iterations (2) reached',
    })
  })

  it('reads the verdict from the fit result or its params, and a run under it that diverged', () => {
    expect(fitEnd({ converged: true }, [end('converged', 'small gradient')])).toEqual({
      status: 'converged',
      reason: 'small gradient',
    })
    expect(fitEnd({ params: { converged: false } }, [])).toEqual({
      status: 'completed',
      reason: 'the solver stopped before it converged',
    })
    expect(fitEnd({ converged: true }, [end('diverged', 'not finite')]).status).toBe('diverged')
    expect(fitEnd({ status: 'stopped' }, []).status).toBe('stopped')
    expect(fitEnd({ status: 'unknown' }, [])).toEqual({
      status: 'completed',
      reason: 'the fit is one call: it has no iterations to record',
    })
  })
})
