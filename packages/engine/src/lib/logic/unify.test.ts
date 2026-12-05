import { describe, expect, it } from 'vitest'
import { messages, policies, recorder, runAlgorithm, subSteps, tracePolicy } from '../trace/index.ts'
import {
  applySubstitution,
  applySubstitutionBounded,
  Bindings,
  compareTerms,
  composeSubstitutions,
  ELLIPSIS,
  isVariant,
  list,
  listItems,
  martelliMontanari,
  matchTerm,
  mgu,
  num,
  parseTerm,
  renameApart,
  restrictSubstitution,
  type Substitution,
  substitutionToString,
  type Term,
  termToString,
  termVariables,
  type UnificationEvent,
  unificationAlgorithm,
  unify,
  variable,
} from './index.ts'

const t = (s: string): Term => parseTerm(s)
const same = (a: Term, b: Term): boolean => compareTerms(a, b) === 0

describe('unification', () => {
  it('finds most general unifiers', () => {
    expect(substitutionToString(mgu(t('f(X, g(Y, a))'), t('f(h(Z), g(Z, W))')))).toBe('{W/a, X/h(Z), Y/Z}')
    expect(mgu(t('f(X, X)'), t('f(a, b)'))).toBeNull()
    expect(mgu(t('X'), t('f(X)'))).toBeNull()
    expect(unify(t('X'), t('f(X)'))).not.toBeNull()
    expect(mgu(t('p(X, Y, Z)'), t('p(Y, Z, c)'))?.get('X')).toEqual(t('c'))
    expect(mgu(t('1'), t('1.0'))).toBeNull()
  })

  it('composes, restricts and renames', () => {
    const s1: Substitution = new Map([['X', t('f(Y)')]])
    const s2: Substitution = new Map([['Y', t('b')]])
    const c = composeSubstitutions(s1, s2)
    const term = t('g(X, Y, Z)')
    expect(same(applySubstitution(term, c), applySubstitution(applySubstitution(term, s1), s2))).toBe(true)
    expect(substitutionToString(restrictSubstitution(c, t('p(X)')))).toBe('{X/f(b)}')
    const r = renameApart({ head: t('p(X, Y)'), body: [t('q(X)')] }, 0)
    expect(isVariant(r.clause.head, t('p(X, Y)'))).toBe(true)
    expect(termVariables(r.clause.head).every((v) => v.name.startsWith('_'))).toBe(true)
    expect(matchTerm(t('f(X, X)'), t('f(a, b)'))).toBeNull()
  })

  it('binds and undoes with a trail', () => {
    const b = new Bindings()
    const m0 = b.mark()
    expect(b.unify(t('f(X, Y)'), t('f(Y, a)'))).toBe(true)
    expect(same(b.resolve(t('X')), t('a'))).toBe(true)
    let undone = false
    b.onUndo(() => {
      undone = true
    })
    b.undo(m0)
    expect([b.size, undone]).toEqual([0, true])
    expect(b.unify(t('X'), t('f(X)'), true)).toBe(false)
  })

  it('traces the Martelli-Montanari rules', () => {
    const r = martelliMontanari(t('f(X, b)'), t('f(a, Y)'))
    expect(r.steps.map((s) => s.rule)).toEqual(['decompose', 'eliminate', 'swap', 'eliminate', 'solved'])
    expect(martelliMontanari(t('f(a)'), t('g(a)')).status).toBe('clash')
    expect(martelliMontanari(t('f(X)'), t('f(X)')).steps.map((s) => s.rule)).toEqual(['decompose', 'delete', 'solved'])
    expect(() => martelliMontanari(t('a'))).toThrow()
    const rec = recorder()
    runAlgorithm(unificationAlgorithm([{ left: t('g(X)'), right: t('g(c)') }]), {
      maxSteps: 10,
      tracer: rec,
      policy: policies.teaching,
    })
    expect(messages(rec.run(), 'rule').map((m) => (m.payload as { rule: string }).rule)).toEqual([
      'decompose',
      'eliminate',
    ])
  })

  it('records what happened inside each step as sub-step events, in order', () => {
    const rec = recorder()
    const equations = [{ left: t('f(X, g(X), Z)'), right: t('f(a, Y, Y)') }]
    runAlgorithm(unificationAlgorithm(equations), {
      maxSteps: 20,
      tracer: rec,
      policy: tracePolicy({ messages: true }),
    })
    const events = subSteps<UnificationEvent>(rec.run())
    const at = (step: number): string[] =>
      events
        .filter((e) => e.step === step)
        .map((e) =>
          e.event.event === 'rule'
            ? `${e.event.rule} ${e.event.equation}`
            : e.event.event === 'equation'
              ? `+ ${e.event.equation}`
              : `${e.event.before} -> ${e.event.after}`,
        )
    // Step 0 decomposes into three equations; step 1 eliminates X and rewrites g(X) = Y.
    expect(at(0)).toEqual(['decompose f(X,g(X),Z) = f(a,Y,Y)', '+ X = a', '+ g(X) = Y', '+ Z = Y'])
    expect(at(1)).toEqual(['eliminate X = a', 'g(X) = Y -> g(a) = Y'])
    expect(events.filter((e) => e.step === 1).map((e) => e.index)).toEqual([0, 1])
    // Only the rules, by path.
    expect(subSteps(rec.run(), { kind: 'rule' }).length).toBe(events.filter((e) => e.kind === 'rule').length)
  })

  it('without the occurs check eliminates X = t with X in t, as Prolog =/2 (ST-7)', () => {
    const on = martelliMontanari(t('f(X, g(X))'), t('f(Y, Y)'))
    expect(on.status).toBe('occurs')
    const off = martelliMontanari(t('f(X, g(X))'), t('f(Y, Y)'), { occursCheck: false })
    expect(off.status).toBe('unified')
    expect(substitutionToString(off.unifier)).toBe('{X/g(Y), Y/g(Y)}')
    expect(off.steps.map((s) => s.rule)).toEqual(['decompose', 'eliminate', 'swap', 'eliminate', 'solved'])
    // The same binding as the unification of the resolution engine without the check.
    const prolog = unify(t('f(X, g(X))'), t('f(Y, Y)'))
    expect(termToString(applySubstitution(t('Y'), prolog ?? new Map()))).toBe('g(Y)')
    const rec = recorder()
    runAlgorithm(unificationAlgorithm([{ left: t('Y'), right: t('g(Y)') }], { occursCheck: false }), {
      maxSteps: 5,
      tracer: rec,
      policy: tracePolicy({ messages: true }),
    })
    expect(subSteps<UnificationEvent>(rec.run(), { kind: 'rule' })[0]?.event).toEqual({
      event: 'rule',
      rule: 'eliminate',
      equation: 'Y = g(Y)',
      occurs: true,
    })
  })
})

/** The terms of a list of `n` numbers 0, 1, 2, ... ending in `tail`. */
const numberList = (n: number, tail?: Term): Term =>
  list(
    Array.from({ length: n }, (_, i) => num(i)),
    tail,
  )

/** The number of nodes of a term (atoms, numbers, variables and compounds), counted without recursion. */
function nodeCount(term: Term): number {
  const stack: Term[] = [term]
  let n = 0
  for (let x = stack.pop(); x !== undefined; x = stack.pop()) {
    n++
    if (x.kind === 'compound') for (const a of x.args) stack.push(a)
  }
  return n
}

describe('applySubstitution on long terms', () => {
  it('resolves a list of 40,000 items with a bound tail (the recursion used to overflow near 5,000)', () => {
    const n = 40_000
    const s: Substitution = new Map([['T', list([num(-1), num(-2)])]])
    const r = applySubstitution(numberList(n, variable('T')), s)
    const items = listItems(r)
    expect(items?.length).toBe(n + 2)
    expect(items?.[0]).toEqual(num(0))
    expect(items?.[n - 1]).toEqual(num(n - 1))
    expect(items?.slice(n)).toEqual([num(-1), num(-2)])
  })

  it('resolves a list whose every tail is a bound variable, 40,000 cells deep', () => {
    const n = 40_000
    const s = new Map<string, Term>()
    for (let i = 0; i < n; i++) {
      s.set(`T${i}`, { kind: 'compound', functor: '.', args: [num(i), variable(`T${i + 1}`)] })
    }
    s.set(`T${n}`, parseTerm('[]'))
    const items = listItems(applySubstitution(variable('T0'), s))
    expect(items?.length).toBe(n)
    expect(items?.[n - 1]).toEqual(num(n - 1))
  })

  it('shares what it leaves unchanged, a list included, and leaves a term without bound variables as it is', () => {
    const ground = numberList(2000)
    expect(applySubstitution(ground, new Map())).toBe(ground)
    const open = numberList(2000, variable('T'))
    expect(applySubstitution(open, new Map())).toBe(open)
    const term = t('f(g(X), h(c), [1,2,3], k(Y))')
    const r = applySubstitution(term, new Map([['X', t('a')]])) as Extract<Term, { kind: 'compound' }>
    const original = term as Extract<Term, { kind: 'compound' }>
    expect(r.args[1]).toBe(original.args[1])
    expect(r.args[2]).toBe(original.args[2])
    expect(r.args[3]).toBe(original.args[3])
    expect(r.args[0]).not.toBe(original.args[0])
  })

  it('keeps writing a variable at the point where a cycle recurs, along a list as elsewhere', () => {
    const s: Substitution = new Map([
      ['C', t('[a|C]')],
      ['X', t('f(Y)')],
      ['Y', t('g(X)')],
    ])
    expect(termToString(applySubstitution(t('[1,2|C]'), s))).toBe('[1,2,a|C]')
    expect(termToString(applySubstitution(t('p(X, C)'), s))).toBe('p(f(g(X)),[a|C])')
    expect(termToString(applySubstitution(t('X'), new Map([['X', t('X')]])))).toBe('X')
  })

  it('writes the same terms as before for lists of 2,000 items', () => {
    const s: Substitution = new Map([['T', t('[x,y]')]])
    const r = applySubstitution(numberList(2000, variable('T')), s)
    expect(listItems(r)?.length).toBe(2002)
    expect(termToString(r).slice(0, 12)).toBe('[0,1,2,3,4,5')
    expect(termToString(r).endsWith('1998,1999,x,y]')).toBe(true)
  })
})

describe('applySubstitutionBounded', () => {
  const tail = (n: number): string => `[${Array.from({ length: n }, (_, i) => i + 1).join(',')}]`
  const s: Substitution = new Map([['L', t(tail(8))]])

  it('writes a goal that fits as applySubstitution does, and cuts a long list at the budget', () => {
    expect(termToString(applySubstitutionBounded(t('len(L, K)'), s, 100))).toBe('len([1,2,3,4,5,6,7,8],K)')
    expect(termToString(applySubstitutionBounded(t('len(L, K)'), s, 10))).toBe('len([1,2,3|...],K)')
    expect(termToString(applySubstitutionBounded(t('len(L, K)'), s, 5))).toBe('len([1|...],K)')
    expect(termToString(applySubstitutionBounded(t('len(L, K)'), s, 3))).toBe('len(...,K)')
    expect(termToString(applySubstitutionBounded(t('len(L, K)'), s, 1))).toBe('...')
    expect(applySubstitutionBounded(t('len(L, K)'), s, 1)).toBe(ELLIPSIS)
  })

  it('keeps every argument of an opened compound visible to its own top', () => {
    const term = t('f(g(a,b,c), h(d,e), k)')
    expect(termToString(applySubstitutionBounded(term, new Map(), 9))).toBe('f(g(a,b,c),h(d,e),k)')
    expect(termToString(applySubstitutionBounded(term, new Map(), 8))).toBe('f(g(a,b,c),...,k)')
    expect(termToString(applySubstitutionBounded(term, new Map(), 6))).toBe('f(...,h(d,e),k)')
    expect(termToString(applySubstitutionBounded(term, new Map(), 4))).toBe('f(...,...,k)')
  })

  it('costs the same for a list of 40,000 items as for one of 400, and stays within the budget', () => {
    const big = applySubstitutionBounded(numberList(40_000, variable('T')), new Map([['T', t('[]')]]), 200)
    const small = applySubstitutionBounded(numberList(400, variable('T')), new Map([['T', t('[]')]]), 200)
    expect(nodeCount(big)).toBeLessThanOrEqual(200)
    expect(termToString(big)).toBe(termToString(small))
    expect(termToString(big).endsWith('|...]')).toBe(true)
  })

  it('follows bound variables through the cut as through the whole term', () => {
    const s2: Substitution = new Map([
      ['A', t('f(B, B)')],
      ['B', t('g(C)')],
      ['C', t('[1,2,3,4,5,6]')],
    ])
    expect(termToString(applySubstitutionBounded(t('p(A)'), s2, 1000))).toBe(
      termToString(applySubstitution(t('p(A)'), s2)),
    )
    expect(termToString(applySubstitutionBounded(t('p(A)'), s2, 14))).toBe('p(f(g([1,2,3,4|...]),g(...)))')
  })

  it('rejects a budget below one', () => {
    expect(() => applySubstitutionBounded(t('a'), new Map(), 0)).toThrow(/budget/)
    expect(() => applySubstitutionBounded(t('a'), new Map(), Number.NaN)).toThrow(/budget/)
    expect(applySubstitutionBounded(t('f(a)'), new Map(), Number.POSITIVE_INFINITY)).toEqual(t('f(a)'))
  })

  it('is on the bindings store, and sees what is bound at that moment', () => {
    const b = new Bindings()
    const m = b.mark()
    b.unify(t('f(X, Y)'), t('f(L, a)'))
    b.unify(t('L'), t(tail(6)))
    expect(termToString(b.resolveBounded(t('p(X, Y)'), 100))).toBe('p([1,2,3,4,5,6],a)')
    expect(termToString(b.resolveBounded(t('p(X, Y)'), 9))).toBe('p([1,2,3|...],a)')
    b.undo(m)
    expect(termToString(b.resolveBounded(t('p(X, Y)'), 9))).toBe('p(X,Y)')
  })
})

describe('Bindings.resolveShared', () => {
  it('gives what resolve gives, and the same ground term again for a list it has already resolved', () => {
    const b = new Bindings()
    b.unify(t('p(L, N)'), t('p([1,2,3|T], 7)'))
    b.unify(t('T'), t('[4,5]'))
    const first = b.resolveShared(t('q(L, N)'))
    expect(termToString(first)).toBe('q([1,2,3,4,5],7)')
    expect(first).toEqual(b.resolve(t('q(L, N)')))
    const goal = t('len(L, K)')
    const a = b.resolveShared(goal)
    const c = b.resolveShared(goal)
    expect(a).toEqual(c)
    // The list under L was resolved once: both answers hold the very same term for it.
    expect(a.kind === 'compound' && c.kind === 'compound' && a.args[0] === c.args[0]).toBe(true)
  })

  it('forgets what it remembered when a binding it used is undone, even when others take the place of the trail', () => {
    const b = new Bindings()
    b.unify(t('X'), t('g(Y, a)'))
    const m = b.mark()
    b.unify(t('Y'), t('b'))
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(b,a))')
    b.undo(m)
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(Y,a))')
    // The trail is as high as it was, with another binding on top.
    b.unify(t('Y'), t('c'))
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(c,a))')
    b.undo(m)
    b.unify(t('W'), t('d'))
    b.unify(t('Y'), t('e'))
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(e,a))')
  })

  it('keeps what does not depend on an undone binding', () => {
    const b = new Bindings()
    b.unify(t('X'), t('g(a, [1,2,3])'))
    const first = b.resolveShared(t('f(X)'))
    const m = b.mark()
    b.unify(t('Y'), t('z'))
    b.undo(m)
    const again = b.resolveShared(t('f(X)'))
    expect(again).toEqual(first)
    expect(termToString(again)).toBe('f(g(a,[1,2,3]))')
  })

  it('does not remember a term that still has a variable in it, so a later binding shows', () => {
    const b = new Bindings()
    b.unify(t('X'), t('g(Y, a)'))
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(Y,a))')
    b.unify(t('Y'), t('b'))
    expect(termToString(b.resolveShared(t('f(X)')))).toBe('f(g(b,a))')
  })

  it('stops at a cycle as resolve does', () => {
    const b = new Bindings()
    b.bind('X', t('f(X, a)'))
    expect(b.resolveShared(t('g(X)'))).toEqual(b.resolve(t('g(X)')))
    expect(termToString(b.resolveShared(t('g(X)')))).toBe(termToString(b.resolve(t('g(X)'))))
  })

  it('resolves a list of 40,000 items bound through a chain of variables, and again at once', () => {
    const b = new Bindings()
    const n = 40_000
    b.bind('L', numberList(n, variable('T')))
    b.bind('T', t('[a,b]'))
    const one = b.resolveShared(t('p(L)'))
    const two = b.resolveShared(t('p(L)'))
    expect(nodeCount(one)).toBe(1 + 2 * n + 5)
    expect(nodeCount(b.resolve(t('p(L)')))).toBe(1 + 2 * n + 5)
    // The second call finds the list it resolved the first time.
    expect(one.kind === 'compound' && two.kind === 'compound' && one.args[0] === two.args[0]).toBe(true)
  })
})
