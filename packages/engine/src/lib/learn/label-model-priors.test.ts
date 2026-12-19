import { describe, expect, it } from 'vitest'
import { labelModel } from './weak-supervision.ts'

// The class balance of the label model is estimated inside its algorithm, to a tolerance and on the tape (review
// P2-12); before, 25 EM steps ran after the run, whatever their change, and nothing reported them.
type Events = readonly {
  readonly type: string
  readonly name?: string
  readonly status?: string
  readonly reason?: string
}[]
const votes = Array.from({ length: 60 }, (_, i) => {
  const t = i < 48 ? 0 : 1
  const vote = (j: number): number => ((i * 7 + j * 13) % 10 < 2 ? 1 - t : t)
  return [vote(0), vote(1), (i * 3) % 5 === 0 ? -1 : vote(2), vote(3)]
})

describe('the class balance of the label model', () => {
  it('is an EM phase of the run, logged as priorChange, and the run ends when it settles', () => {
    const f = labelModel()
      .withObservables({ fit: { 'solver/priorChange': true } })
      .fit({ x: votes })
    const events = (f as unknown as { run: { events: Events } }).run.events
    expect(events.filter((e) => e.type === 'metric' && e.name === 'solver/priorChange').length).toBeGreaterThan(0)
    const end = events.find((e) => e.type === 'end')
    expect(end?.status).toBe('converged')
    expect(end?.reason).toMatch(/^accuracies and class balance settled/)
  })

  it('is a fixed point: the mean posterior is the prior', () => {
    const f = labelModel().fit({ x: votes })
    const k = f.priors.length
    for (let c = 0; c < k; c++) {
      const meanPosterior = f.posterior.reduce((a, r) => a + (r[c] ?? 0), 0) / f.posterior.length
      expect(Math.abs(meanPosterior - (f.priors[c] ?? 0))).toBeLessThan(1e-9)
    }
  })

  it('is the given one when classBalance is set, and the run ends with the accuracies', () => {
    const f = labelModel({ classBalance: [0.5, 0.5] }).fit({ x: votes })
    expect(f.priors).toEqual([0.5, 0.5])
    const events = (f as unknown as { run: { events: Events } }).run.events
    expect(events.find((e) => e.type === 'end')?.reason).toMatch(/^accuracies settled/)
  })
})
