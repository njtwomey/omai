import { describe, expect, it } from 'vitest'
import { hingeMrfMap } from './hinge-mrf.ts'
import { groundSoftLogic, learnSoftLogicWeights } from './soft-logic.ts'

describe('groundSoftLogic', () => {
  it('grounds an implication with one observed side into a single-variable hinge', () => {
    const g = groundSoftLogic([{ weight: 2, rule: 'a(X) -> b(X)' }], ['x'], { 'a(x)': 0.8 })
    expect(g.atoms).toEqual(['b(x)'])
    expect(g.potentials).toHaveLength(1)
    expect(g.potentials[0]?.constant).toBeCloseTo(0.8, 12)
    expect(g.potentials[0]?.terms).toEqual([[0, -1]])
    expect(g.potentials[0]?.weight).toBe(2)
  })

  it('uses the Lukasiewicz distance: two body literals give max(0, a + b - 1 - h)', () => {
    const g = groundSoftLogic([{ weight: 1, rule: 'a(X) & b(X) -> c(X)' }], ['x'], {})
    expect(g.atoms).toEqual(['a(x)', 'b(x)', 'c(x)'])
    expect(g.potentials[0]?.constant).toBe(-1)
    expect(g.potentials[0]?.terms).toEqual([
      [0, 1],
      [1, 1],
      [2, -1],
    ])
  })

  it('turns a negated literal into 1 - x and closes predicates at zero', () => {
    const g = groundSoftLogic([{ weight: 1, rule: 'a(X) -> ~b(X)' }], ['x'], {})
    // max(0, a - (1 - b)) = max(0, a + b - 1).
    expect(g.potentials[0]?.constant).toBe(-1)
    const closed = groundSoftLogic([{ weight: 1, rule: 'a(X) -> b(X)' }], ['x'], {}, { closed: ['a'] })
    expect(closed.potentials).toHaveLength(0)
  })

  it('grounds over all constants per variable, and per variable name when given a record', () => {
    const all = groundSoftLogic([{ weight: 1, rule: 'f(A,B) & v(A) -> w(B)' }], ['p', 'q'], {})
    expect(all.potentials).toHaveLength(4)
    const some = groundSoftLogic([{ weight: 1, rule: 'f(A,B) -> v(B)' }], { A: ['p'], B: ['p', 'q'] }, {})
    expect(some.potentials).toHaveLength(2)
  })

  it('drops the self-pair of a transitive rule: f(p,p) & v(p) -> v(p) has distance max(0, f - 0) only through f, which is never above 1 - 1', () => {
    const g = groundSoftLogic([{ weight: 1, rule: 'f(A,B) & v(A) -> v(B)' }], ['p', 'q'], {})
    expect(g.potentials).toHaveLength(2)
  })

  it('drops ground rules that cannot be violated and rejects bad input', () => {
    // a(x) = 0 makes a(X) -> b(X) always satisfied.
    expect(groundSoftLogic([{ weight: 1, rule: 'a(X) -> b(X)' }], ['x'], { 'a(x)': 0 }).potentials).toHaveLength(0)
    expect(() => groundSoftLogic([{ weight: 1, rule: 'a(X)' }], ['x'], {})).toThrow(/->/)
    expect(() => groundSoftLogic([{ weight: -1, rule: 'a(X) -> b(X)' }], ['x'], {})).toThrow(/non-negative/)
    expect(() => groundSoftLogic([{ weight: 1, rule: 'a(X) -> b(X)' }], ['x'], { 'a(x)': 2 })).toThrow(/\[0, 1\]/)
    expect(() => groundSoftLogic([{ weight: 1, rule: 'a(X) -> b(Y)' }], { X: ['x'] }, {})).toThrow(/no constants/)
  })
})

describe('MAP inference on a grounded voting model', () => {
  // Friends vote alike; a prior pulls every vote towards 0; anna is known to vote 1, bob and carl are unknown.
  const rules = [
    { weight: 3, rule: 'friends(A,B) & votes(A) -> votes(B)', squared: true },
    { weight: 0.5, rule: '-> ~votes(P)', squared: true },
  ]
  const people = ['anna', 'bob', 'carl']
  const evidence = { 'votes(anna)': 1, 'friends(anna,bob)': 1, 'friends(bob,carl)': 1 }

  it('propagates the vote down the friend chain, weaker with each step', () => {
    const g = groundSoftLogic(rules, people, evidence, { closed: ['friends'] })
    const r = hingeMrfMap(g.atoms.length, g.potentials)
    const vote = (p: string): number => r.y[g.atomIndex.get(`votes(${p})`) ?? -1] ?? Number.NaN
    expect(vote('bob')).toBeGreaterThan(0.5)
    expect(vote('bob')).toBeLessThan(1)
    expect(vote('carl')).toBeGreaterThan(0.1)
    expect(vote('carl')).toBeLessThan(vote('bob'))
  })

  it('has the closed form of a single link: squared pulls w1 (1 - b)^2 + w2 b^2 give b = w1 / (w1 + w2)', () => {
    const g = groundSoftLogic(
      rules,
      ['anna', 'bob'],
      { 'votes(anna)': 1, 'friends(anna,bob)': 1 },
      { closed: ['friends'] },
    )
    const r = hingeMrfMap(g.atoms.length, g.potentials)
    expect(r.y[g.atomIndex.get('votes(bob)') ?? -1]).toBeCloseTo(3 / 3.5, 5)
  })

  it('agrees between the exact and the ADMM solver on the grounding', () => {
    const g = groundSoftLogic(rules, people, evidence, { closed: ['friends'] })
    const exact = hingeMrfMap(g.atoms.length, g.potentials)
    const admm = hingeMrfMap(g.atoms.length, g.potentials, { solver: 'admm', maxIterations: 20000 })
    expect(admm.objective).toBeCloseTo(exact.objective, 2)
  })
})

describe('learnSoftLogicWeights', () => {
  const rules = [
    { weight: 1, rule: 'a(X) -> b(X)', squared: true },
    { weight: 1, rule: '-> ~b(X)', squared: true },
  ]

  it('learns the weight ratio that makes the label the MAP value: b = w1 / (w1 + w2)', () => {
    const r = learnSoftLogicWeights(
      rules,
      ['x'],
      { 'a(x)': 1 },
      { labels: { 'b(x)': 0.75 }, rate: 0.5, maxIterations: 300 },
    )
    expect((r.weights[0] ?? 0) / (r.weights[1] ?? 1)).toBeCloseTo(3, 1)
    expect(r.energyGap).toBeCloseTo(0, 3)
  })

  it('leaves the weights alone when the labels already are the MAP state', () => {
    const r = learnSoftLogicWeights(
      rules,
      ['x'],
      { 'a(x)': 1 },
      { labels: { 'b(x)': 0.5 }, rate: 0.5, maxIterations: 50 },
    )
    expect(r.weights[0]).toBeCloseTo(1, 4)
    expect(r.weights[1]).toBeCloseTo(1, 4)
  })

  it('keeps weights non-negative', () => {
    const r = learnSoftLogicWeights(rules, ['x'], { 'a(x)': 1 }, { labels: { 'b(x)': 1 }, rate: 2, maxIterations: 30 })
    for (const w of r.weights) expect(w).toBeGreaterThanOrEqual(0)
    // A label of one needs the prior to vanish.
    expect(r.weights[1]).toBeLessThan(0.2 * (r.weights[0] ?? 1))
  })
})
