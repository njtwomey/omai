import { describe, expect, it } from 'vitest'
import { tensor, toFlat } from '../tensor/index.ts'
import { messages, observedRun, policies, recorder, runAlgorithm, validateAgainstSchema } from '../trace/index.ts'
import {
  cdcl,
  cdclAlgorithm,
  cdclChannels,
  cnf,
  dpll,
  dpllAlgorithm,
  maxsat,
  maxsatAlgorithm,
  parseDimacs,
  toDimacs,
  unsatCore,
  walksat,
} from './index.ts'

describe('SAT solvers', () => {
  it('reads and writes DIMACS', () => {
    const f = parseDimacs('c a comment\np cnf 4 3\n1 -2 0\n2 3\n -4 0\n4 0\n')
    expect(f.clauses).toEqual([[1, -2], [2, 3, -4], [4]])
    expect(parseDimacs(toDimacs(f, ['round trip']))).toEqual(f)
    expect(() => parseDimacs('1 2 0')).toThrow(/header/)
    expect(() => parseDimacs('p cnf 2 1\n1 2')).toThrow(/terminated/)
    expect(() => cnf([[0]])).toThrow(/literal/)
  })

  it('traces CDCL decisions, conflicts and learned clauses', () => {
    // Pigeonhole 4 into 3: unsatisfiable, and needs learning.
    const x = (p: number, h: number): number => 3 * p + h + 1
    const clauses: number[][] = []
    for (let p = 0; p < 4; p++) clauses.push([x(p, 0), x(p, 1), x(p, 2)])
    for (let h = 0; h < 3; h++)
      for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) clauses.push([-x(p, h), -x(q, h)])
    const f = cnf(clauses)
    const rec = recorder()
    const r = cdcl(f, { tracer: rec, policy: policies.teaching })
    expect(r.status).toBe('unsat')
    expect(r.stats.conflicts).toBeGreaterThan(0)
    const run = rec.run()
    expect(messages(run, 'learn').length).toBe(r.stats.learned)
    expect(messages(run, 'decide').length).toBe(r.stats.decisions)
    const schema = cdclAlgorithm(f).schema
    if (schema !== undefined) expect(validateAgainstSchema(run.events, schema)).toEqual([])
    const d = dpll(f)
    expect([d.status, d.stats.backtracks > 0]).toEqual(['unsat', true])
  })

  it('handles empty formulas, empty clauses and budgets', () => {
    expect(cdcl(cnf([], 3)).model).toEqual([-1, -2, -3])
    expect(cdcl(cnf([[]], 1)).status).toBe('unsat')
    expect(dpll(cnf([[]], 1)).status).toBe('unsat')
    expect(dpll(cnf([])).status).toBe('sat')
    expect(walksat(cnf([[1], [-1]]), { maxFlips: 20 }).status).toBe('unknown')
    expect(() => cdcl(cnf([[1]]), { assumptions: [5] })).toThrow(/assumption/)
    const hard = cnf(
      Array.from({ length: 30 }, (_, i) => [((i * 7) % 12) + 1, -(((i * 5) % 12) + 1), ((i * 3) % 12) + 1]),
    )
    expect(['sat', 'unknown']).toContain(cdcl(hard, { maxConflicts: 1 }).status)
    const steps = runAlgorithm(
      dpllAlgorithm(
        cnf([
          [1, 2],
          [-1, 2],
        ]),
      ),
      { maxSteps: 100 },
    )
    expect(steps.state.status).toBe('sat')
  })

  it('solves MaxSAT and reports unsatisfiable hard parts', () => {
    expect(maxsat({ numVars: 2, hard: [[1], [-1]], soft: [] }).status).toBe('unsat')
    expect(
      maxsat({
        numVars: 2,
        hard: [],
        soft: [
          { clause: [1], weight: 2 },
          { clause: [-1], weight: 1 },
        ],
      }).cost,
    ).toBe(1)
    expect(() => maxsat({ numVars: 1, hard: [[2]], soft: [] })).toThrow(/literal/)
    expect(() => maxsatAlgorithm({ numVars: 1, hard: [], soft: [{ clause: [1], weight: 0 }] })).toThrow(/weight/)
  })
})

describe('why CDCL says no', () => {
  // x1 and x2 are both wanted and cannot both hold; the last two clauses have nothing to do with it.
  const clash = cnf([[1], [2], [-1, -2], [3, 4], [-3, 4]])

  it('names the clauses at fault when the run ends unsatisfiable', () => {
    const out = observedRun(cdclAlgorithm(clash), cdclChannels, { core: true }, { maxSteps: 50 })
    expect(out.status).toBe('converged')
    expect([...toFlat(out.observed.core ?? tensor([]))]).toEqual([0, 1, 2])
  })

  it('names none for a satisfiable formula, also one that fails under assumptions', () => {
    const f = cnf([
      [1, 2],
      [-1, 2],
    ])
    for (const assumptions of [[], [-2]]) {
      const out = observedRun(cdclAlgorithm(f, { assumptions }), cdclChannels, { core: true }, { maxSteps: 50 })
      expect([...toFlat(out.observed.core ?? tensor([9]))]).toEqual([])
    }
  })

  it('writes nothing when the run stopped before it knew the answer', () => {
    // Three pigeons in two holes: unsatisfiable, but not before the first conflict.
    const pigeons = cnf([
      [1, 2],
      [3, 4],
      [5, 6],
      [-1, -3],
      [-1, -5],
      [-3, -5],
      [-2, -4],
      [-2, -6],
      [-4, -6],
    ])
    const out = observedRun(cdclAlgorithm(pigeons, { maxConflicts: 1 }), cdclChannels, { core: true }, { maxSteps: 50 })
    expect(out.status).toBe('completed')
    expect(() => out.observed.core).toThrow(/does not hold this channel/)
    // Given room, the same formula is answered, and then the core is written.
    const whole = observedRun(cdclAlgorithm(pigeons), cdclChannels, { core: true }, { maxSteps: 200 })
    expect(whole.status).toBe('converged')
    expect([...toFlat(whole.observed.core ?? tensor([]))].length).toBeGreaterThan(0)
  })

  it('agrees with unsatCore, and writes nothing unless asked', () => {
    const rec = recorder()
    runAlgorithm(cdclAlgorithm(clash), { maxSteps: 50, tracer: rec, policy: policies.teaching })
    expect(rec.run().events.some((e) => e.type === 'tensor')).toBe(false)
    expect(unsatCore(clash)).toEqual([0, 1, 2])
  })

  it('gives the clause that forced each implied literal', () => {
    // Deciding nothing is needed: 1 is a unit, so 2 and then 3 follow from their clauses.
    const chain = cnf([
      [-1, 2],
      [-2, 3],
      [1, 4],
      [-4, 1],
    ])
    const rec = recorder()
    runAlgorithm(cdclAlgorithm(chain), { maxSteps: 50, tracer: rec, policy: policies.teaching })
    const steps = messages(rec.run(), 'propagate').map((m) => m.payload as { literals: number[]; because: number[][] })
    expect(steps.length).toBeGreaterThan(0)
    for (const { literals, because } of steps) {
      expect(because).toHaveLength(literals.length)
      for (const [i, literal] of literals.entries()) expect(because[i]).toContain(literal)
    }
  })
})
