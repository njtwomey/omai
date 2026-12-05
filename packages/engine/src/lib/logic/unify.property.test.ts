import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { plainTerm } from '../../testing/logic.ts'
import {
  applySubstitution,
  applySubstitutionBounded,
  Bindings,
  compareTerms,
  ELLIPSIS,
  isVariant,
  martelliMontanari,
  mgu,
  type Substitution,
  type Term,
  termVariables,
} from './index.ts'

const same = (a: Term, b: Term): boolean => compareTerms(a, b) === 0

/** A random instance of a term: some of its variables replaced by random terms over other variables. */
const instancePair = fc
  .tuple(plainTerm(3, ['X', 'Y', 'Z']), plainTerm(2, ['U', 'V']), plainTerm(2, ['U', 'V']), plainTerm(2, ['U', 'V']))
  .map(([a, x, y, z]) => {
    const theta: Substitution = new Map([
      ['X', x],
      ['Y', y],
      ['Z', z],
    ])
    return { a, theta }
  })

describe('unification properties', () => {
  it('a unifier makes both sides identical, and agrees with Martelli-Montanari', () => {
    fc.assert(
      fc.property(plainTerm(3), plainTerm(3, ['X', 'Y', 'W']), (a, b) => {
        const s = mgu(a, b)
        const mm = martelliMontanari(a, b)
        expect(s === null).toBe(mm.unifier === null)
        expect(mgu(b, a) === null).toBe(s === null)
        if (s !== null && mm.unifier !== null) {
          expect(same(applySubstitution(a, s), applySubstitution(b, s))).toBe(true)
          expect(isVariant(applySubstitution(a, s), applySubstitution(a, mm.unifier))).toBe(true)
          // Idempotent: no bound variable occurs in a binding.
          for (const v of s.values()) for (const w of termVariables(v)) expect(s.has(w.name)).toBe(false)
        }
      }),
      { numRuns: 300 },
    )
  })

  it('is most general: every unifier factors through the mgu', () => {
    fc.assert(
      fc.property(instancePair, ({ a, theta }) => {
        const target = applySubstitution(a, theta)
        const s = mgu(a, target)
        expect(s).not.toBeNull()
        if (s === null) return
        // theta unifies a and target; it must equal s followed by theta on a's variables.
        for (const v of termVariables(a)) {
          expect(same(applySubstitution(applySubstitution(v, s), theta), applySubstitution(v, theta))).toBe(true)
        }
      }),
      { numRuns: 300 },
    )
  })
})

/** The recursive `applySubstitution` this module had before it walked the last argument in a loop, kept as the reference. */
function referenceApply(t: Term, s: Substitution): Term {
  const active = new Set<string>()
  const go = (x: Term): Term => {
    if (x.kind === 'var') {
      const b = s.get(x.name)
      if (b === undefined || active.has(x.name)) return x
      active.add(x.name)
      const r = go(b)
      active.delete(x.name)
      return r
    }
    if (x.kind !== 'compound') return x
    let changed = false
    const args = x.args.map((a) => {
      const r = go(a)
      if (r !== a) changed = true
      return r
    })
    return changed ? { kind: 'compound', functor: x.functor, args } : x
  }
  return go(t)
}

/** A random substitution over X, Y, Z (its bindings may mention X, Y, Z again, so some are cyclic). */
const substitution = fc
  .array(fc.tuple(fc.constantFrom('X', 'Y', 'Z'), plainTerm(2)), { maxLength: 4 })
  .map((pairs): Substitution => new Map(pairs))

const nodesOf = (t: Term): Set<Term> => {
  const out = new Set<Term>()
  const stack: Term[] = [t]
  for (let x = stack.pop(); x !== undefined; x = stack.pop()) {
    out.add(x)
    if (x.kind === 'compound') for (const a of x.args) stack.push(a)
  }
  return out
}

/** The paths of the compounds of `result` that are objects of the input (what the substitution left shared). */
const sharedPaths = (result: Term, input: ReadonlySet<Term>, path = '', out: string[] = []): string[] => {
  if (result.kind === 'compound') {
    if (input.has(result)) out.push(path)
    for (let i = 0; i < result.args.length; i++) sharedPaths(result.args[i] as Term, input, `${path}/${i}`, out)
  }
  return out
}

/** The number of nodes of a term counted with multiplicity (a shared subterm counts at each place it occurs). */
function nodeCount(term: Term): number {
  const stack: Term[] = [term]
  let n = 0
  for (let x = stack.pop(); x !== undefined; x = stack.pop()) {
    n++
    if (x.kind === 'compound') for (const a of x.args) stack.push(a)
  }
  return n
}

describe('applySubstitution against the recursive version', () => {
  it('gives the same terms, cycles and shared subterms included', () => {
    fc.assert(
      fc.property(plainTerm(4), substitution, (term, s) => {
        const before = referenceApply(term, s)
        const after = applySubstitution(term, s)
        expect(after).toEqual(before)
        const input = new Set<Term>([...nodesOf(term), ...[...s.values()].flatMap((v) => [...nodesOf(v)])])
        expect(sharedPaths(after, input)).toEqual(sharedPaths(before, input))
      }),
      { numRuns: 500 },
    )
  })
})

describe('applySubstitutionBounded properties', () => {
  it('writes at most the budget, and exactly applySubstitution when the term fits', () => {
    fc.assert(
      fc.property(plainTerm(4), substitution, fc.integer({ min: 1, max: 30 }), (term, s, budget) => {
        const full = applySubstitution(term, s)
        const cut = applySubstitutionBounded(term, s, budget)
        expect(nodeCount(cut)).toBeLessThanOrEqual(budget)
        if (nodeCount(full) <= budget) {
          expect(cut).toEqual(full)
          const input = new Set<Term>([...nodesOf(term), ...[...s.values()].flatMap((v) => [...nodesOf(v)])])
          expect(sharedPaths(cut, input)).toEqual(sharedPaths(full, input))
        } else {
          expect(nodesOf(cut).has(ELLIPSIS)).toBe(true)
        }
      }),
      { numRuns: 500 },
    )
  })

  it('writes what comes before its first cut as the whole term has it (depth first, left to right)', () => {
    fc.assert(
      fc.property(plainTerm(4), substitution, fc.integer({ min: 1, max: 20 }), (term, s, budget) => {
        const preorder = (t: Term): string[] => {
          const out: string[] = []
          const stack: Term[] = [t]
          for (let x = stack.pop(); x !== undefined; x = stack.pop()) {
            out.push(
              x.kind === 'compound' ? `${x.functor}/${x.args.length}` : x === ELLIPSIS ? '...' : JSON.stringify(x),
            )
            if (x.kind === 'compound') for (let i = x.args.length - 1; i >= 0; i--) stack.push(x.args[i] as Term)
          }
          return out
        }
        // What a budget wrote before its first cut is a prefix of the whole term's nodes in that order.
        const full = preorder(applySubstitution(term, s))
        const cut = preorder(applySubstitutionBounded(term, s, budget))
        const firstCut = cut.indexOf('...')
        const written = firstCut < 0 ? cut : cut.slice(0, firstCut)
        expect(written).toEqual(full.slice(0, written.length))
      }),
      { numRuns: 300 },
    )
  })
})

type Step =
  | { readonly kind: 'bind'; readonly name: string; readonly term: number }
  | { readonly kind: 'mark' }
  | { readonly kind: 'undo'; readonly mark: number }
  | { readonly kind: 'resolve'; readonly term: number }

const VARS = ['X', 'Y', 'Z', 'W']

/** Small terms with more atoms than variables, so that chains of bindings often end in a ground term. */
const mostlyGround: fc.Arbitrary<Term> = fc
  .letrec<{ term: Term }>((tie) => ({
    term: fc.oneof(
      { depthSize: 'small', withCrossShrink: true },
      fc.oneof(
        { weight: 3, arbitrary: fc.constantFrom('a', 'b').map((n): Term => ({ kind: 'atom', name: n })) },
        { weight: 2, arbitrary: fc.constantFrom(...VARS).map((n): Term => ({ kind: 'var', name: n })) },
      ),
      fc
        .tuple(fc.constantFrom('f', 'g'), fc.array(tie('term'), { minLength: 1, maxLength: 2 }))
        .map(([f, args]): Term => ({ kind: 'compound', functor: f, args })),
    ),
  }))
  .term.filter((t) => nodeCount(t) <= 12)

describe('Bindings.resolveShared against resolve', () => {
  it('gives the same terms through binding, undoing and rebinding, cycles included (property)', () => {
    fc.assert(
      fc.property(
        fc.array(mostlyGround, { minLength: 3, maxLength: 6 }),
        fc.array(
          fc.oneof(
            {
              weight: 4,
              arbitrary: fc.record({
                kind: fc.constant('bind' as const),
                name: fc.constantFrom(...VARS),
                term: fc.nat(5),
              }),
            },
            { weight: 1, arbitrary: fc.record({ kind: fc.constant('mark' as const) }) },
            { weight: 2, arbitrary: fc.record({ kind: fc.constant('undo' as const), mark: fc.nat(8) }) },
            { weight: 5, arbitrary: fc.record({ kind: fc.constant('resolve' as const), term: fc.nat(9) }) },
          ),
          { minLength: 20, maxLength: 40, size: 'max' },
        ),
        (pool, steps: Step[]) => {
          const b = new Bindings()
          const marks: number[] = [0]
          const pick = (i: number): Term => pool[i % pool.length] as Term
          // What a resolve is asked of: the terms of the pool, and the variables themselves.
          const asked = [...pool, ...VARS.map((n): Term => ({ kind: 'var', name: n }))]
          for (const step of steps) {
            if (step.kind === 'bind') {
              if (b.get(step.name) === undefined) b.bind(step.name, pick(step.term))
            } else if (step.kind === 'mark') marks.push(b.mark())
            else if (step.kind === 'undo') {
              const m = marks[step.mark % marks.length] as number
              if (m <= b.mark()) b.undo(m)
              while (marks.length > 1 && (marks[marks.length - 1] as number) > b.mark()) marks.pop()
            } else {
              const t = asked[step.term % asked.length] as Term
              const full = b.resolve(t)
              expect(b.resolveShared(t)).toEqual(full)
              // A second call, which finds what the first remembered, gives the same again.
              expect(b.resolveShared(t)).toEqual(full)
            }
          }
          // Every term of the pool and every variable, at the end.
          for (const t of asked) {
            expect(b.resolveShared(t)).toEqual(b.resolve(t))
          }
        },
      ),
      { numRuns: 1000 },
    )
  })
})
