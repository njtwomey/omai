import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { type Bindings, factKey, match, Store } from './_relations.ts'
import { atom, compound, type Fact, num, parseTerm, type Term, termToString, variable } from './index.ts'

const fact = (s: string): Fact => parseTerm(s)

/** A constant: an atom (some that need quotes), an integer, a float. 1 and 1.0 are different constants. */
const constant: fc.Arbitrary<Term> = fc.oneof(
  fc.constantFrom('a', 'b', 'c', 'a b', "it's", '1', '[]').map((n) => atom(n)),
  fc.constantFrom(0, 1, 2, -1, 10).map((n) => num(n)),
  fc.constantFrom(1, 2, 0.5, -0.5).map((n) => num(n, true)),
)

/** A ground fact over p/3, q/2 and r/0 (r is an atom). */
const groundFact: fc.Arbitrary<Fact> = fc.oneof(
  fc.tuple(constant, constant, constant).map(([x, y, z]) => compound('p', [x, y, z])),
  fc.tuple(constant, constant).map(([x, y]) => compound('q', [x, y])),
  fc.constant(atom('r')),
)

describe('Store keys', () => {
  it('give two facts the same key exactly when their printed texts are the same', () => {
    const store = new Store()
    fc.assert(
      fc.property(groundFact, groundFact, (a, b) => {
        expect(store.keyOf(a) === store.keyOf(b)).toBe(factKey(a) === factKey(b))
      }),
      { numRuns: 2000 },
    )
  })

  it('tell 1 from 1.0, an atom from a number with the same text, and a variable from an atom', () => {
    const store = new Store()
    const keys = [
      'p(1)',
      'p(1.0)',
      "p('1')",
      'p(a)',
      'p(A)',
      'p(_a)',
      "p('_a')",
      'p(a,b)',
      'p(b,a)',
      'p(b)',
      'q(a)',
      'a',
    ].map((s) => store.keyOf(fact(s)))
    expect(new Set(keys).size).toBe(keys.length)
  })
})

describe('Store', () => {
  it('keeps each predicate in insertion order, ignores a repeated fact and counts', () => {
    const s = new Store()
    expect(s.add(fact('e(1,2)'), null)).toBe(true)
    expect(s.add(fact('f(a)'), null)).toBe(true)
    expect(s.add(fact('e(1,2)'), { rule: 3, premises: [], round: 1 })).toBe(false)
    expect(s.add(fact('e(0,1)'), null)).toBe(true)
    expect(s.size).toBe(3)
    expect([...s.byPred.keys()]).toEqual(['e/2', 'f/1'])
    expect(s.get('e/2').map((f) => termToString(f))).toEqual(['e(1,2)', 'e(0,1)'])
    expect(s.get('missing/1')).toEqual([])
    expect([s.has(fact('e(0,1)')), s.has(fact('e(0,2)')), s.has(fact('e(0.0,1)'))]).toEqual([true, false, false])
  })

  it('writes the derivations by fact text, in the order the facts were added, when first read', () => {
    const s = new Store()
    s.add(fact('e(1,2)'), null)
    s.add(fact('p(1,2)'), { rule: 0, premises: [fact('e(1,2)')], round: 1 })
    s.add(fact('p(1,3)'), { rule: 1, premises: [], round: 2 })
    expect([...s.derivations.keys()]).toEqual(['p(1,2)', 'p(1,3)'])
    expect(s.derivations.get('p(1,2)')?.premises.length).toBe(1)
    s.add(fact('p(2,3)'), { rule: 1, premises: [], round: 2 })
    expect([...s.derivations.keys()]).toEqual(['p(1,2)', 'p(1,3)', 'p(2,3)'])
  })
})

describe('Store.view', () => {
  const pattern = (s: string): Term => parseTerm(s)
  const texts = (facts: readonly Fact[], from: number, to: number): string[] =>
    facts.slice(from, to).map((f) => termToString(f))

  it('reads only the facts with the bound constant when an argument is bound, in insertion order', () => {
    const s = new Store()
    for (let i = 0; i < 100; i++) s.add(fact(`e(${i}, ${i % 7})`), null)
    const first = s.view('e/2').select(pattern('e(X, Y)'), new Map([['X', num(42)]]))
    expect(texts(first.facts, first.from, first.to)).toEqual(['e(42,0)'])
    const second = s.view('e/2').select(pattern('e(X, Y)'), new Map([['Y', num(3)]]))
    expect(texts(second.facts, second.from, second.to)).toEqual(
      Array.from({ length: 100 }, (_, i) => i)
        .filter((i) => i % 7 === 3)
        .map((i) => `e(${i},3)`),
    )
    const none = s.view('e/2').select(pattern('e(X, Y)'), new Map([['X', num(1000)]]))
    expect(none.to - none.from).toBe(0)
    const constantArgument = s.view('e/2').select(pattern('e(5, Y)'), new Map())
    expect(texts(constantArgument.facts, constantArgument.from, constantArgument.to)).toEqual(['e(5,5)'])
    const unbound = s.view('e/2').select(pattern('e(X, Y)'), new Map())
    expect(unbound.to - unbound.from).toBe(100)
    const anonymous = s.view('e/2').select(compound('e', [variable('_'), variable('Y')]), new Map([['_', num(1)]]))
    expect(anonymous.to - anonymous.from).toBe(100)
  })

  it('reads a range of the insertion order, with the index and without it', () => {
    const s = new Store()
    for (let i = 0; i < 30; i++) s.add(fact(`e(${i % 3}, ${i})`), null)
    const old = s.view('e/2', 0, 12).select(pattern('e(X, Y)'), new Map([['X', num(1)]]))
    expect(texts(old.facts, old.from, old.to)).toEqual(['e(1,1)', 'e(1,4)', 'e(1,7)', 'e(1,10)'])
    const recent = s.view('e/2', 24).select(pattern('e(X, Y)'), new Map([['X', num(1)]]))
    expect(texts(recent.facts, recent.from, recent.to)).toEqual(['e(1,25)', 'e(1,28)'])
    const recentAll = s.view('e/2', 27).select(pattern('e(X, Y)'), new Map())
    expect(texts(recentAll.facts, recentAll.from, recentAll.to)).toEqual(['e(0,27)', 'e(1,28)', 'e(2,29)'])
    expect(s.view('nothing/2').select(pattern('nothing(X, Y)'), new Map()).to).toBe(0)
  })

  it('keeps an index that was built early up to date as facts are added', () => {
    const s = new Store()
    s.add(fact('e(1,a)'), null)
    const before = s.view('e/2').select(pattern('e(X, Y)'), new Map([['X', num(1)]]))
    expect(before.to - before.from).toBe(1)
    s.add(fact('e(1,b)'), null)
    s.add(fact('e(2,c)'), null)
    const after = s.view('e/2').select(pattern('e(X, Y)'), new Map([['X', num(1)]]))
    expect(texts(after.facts, after.from, after.to)).toEqual(['e(1,a)', 'e(1,b)'])
  })

  it('holds every fact a pattern can match, in order, for any pattern, bindings and range (property)', () => {
    const slot = fc.oneof(
      constant,
      fc.constantFrom('X', 'Y', 'Z', '_').map((n) => variable(n)),
    )
    fc.assert(
      fc.property(
        fc.array(fc.tuple(constant, constant, constant), { maxLength: 40 }),
        fc.tuple(slot, slot, slot),
        fc.array(fc.tuple(fc.constantFrom('X', 'Y', 'Z', '_'), constant), { maxLength: 4 }),
        fc.nat(45),
        fc.nat(45),
        (rows, [s0, s1, s2], bound, from, span) => {
          const store = new Store()
          for (const [x, y, z] of rows) store.add(compound('p', [x, y, z]), null)
          const all = store.get('p/3')
          const to = from + span
          const atomPattern = compound('p', [s0, s1, s2])
          const b: Bindings = new Map(bound)
          const expected = all.slice(from, to).filter((f) => match(atomPattern, f, b) !== null)
          // The same answer from a view created before and after the index for the asked position exists.
          for (let round = 0; round < 2; round++) {
            const sl = store.view('p/3', from, to).select(atomPattern, b)
            expect(sl.from).toBeGreaterThanOrEqual(0)
            expect(sl.to).toBeLessThanOrEqual(sl.facts.length)
            const got = sl.facts.slice(sl.from, sl.to).filter((f) => match(atomPattern, f, b) !== null)
            expect(got).toEqual(expected)
            // Every fact the view hands over lies in the range, in insertion order.
            const positions = sl.facts.slice(sl.from, sl.to).map((f) => all.indexOf(f))
            expect(positions.every((p) => p >= from && p < to)).toBe(true)
            expect(positions).toEqual([...positions].sort((x, y) => x - y))
          }
        },
      ),
      { numRuns: 500 },
    )
  })
})
