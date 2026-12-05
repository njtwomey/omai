import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { evaluationOrder, instantiate, joinRule } from './_relations.ts'
import {
  type DatalogResult,
  datalog,
  derivationTree,
  evaluateDatalog,
  type Fact,
  indicator,
  termToString,
} from './index.ts'

// The facts of a Datalog evaluation are keyed by interned constants and each predicate is indexed by the arguments a
// join has bound. These tests hold the evaluation to the one it replaced (facts keyed by their text, every relation
// scanned), fact for fact and in the same order, and pin the order the old code gave on named programs.

/**
 * The bottom-up evaluation as it was before facts were indexed, kept as the reference: facts known by their printed text,
 * every relation scanned from its array, and the relations a semi-naive round reads as "old" and "new" rebuilt as
 * sets of texts each round. It uses the same `joinRule` (scanning a plain array is what that always did).
 */
function referenceEvaluate(src: string, method: 'naive' | 'semi-naive'): Summary {
  const p = datalog(src)
  const stratumOf = new Map<string, number>()
  p.strata.forEach((preds, i) => {
    for (const q of preds) stratumOf.set(q, i)
  })
  const rules = p.rules
    .map((rule, index) => ({ rule, index, order: evaluationOrder(rule), k: stratumOf.get(indicator(rule.head)) ?? 0 }))
    .filter((r) => r.rule.body.length > 0)
  class Plain {
    readonly byPred = new Map<string, Fact[]>()
    readonly keys = new Set<string>()
    readonly derivations = new Map<string, { rule: number; premises: readonly Fact[]; round: number }>()
    add(f: Fact, d: { rule: number; premises: readonly Fact[]; round: number } | null): void {
      const k = termToString(f)
      if (this.keys.has(k)) return
      this.keys.add(k)
      const pred = indicator(f)
      this.byPred.set(pred, [...(this.byPred.get(pred) ?? []), f])
      if (d !== null) this.derivations.set(k, d)
    }
    get(pred: string): readonly Fact[] {
      return this.byPred.get(pred) ?? []
    }
  }
  const store = new Plain()
  for (const r of p.rules) if (r.body.length === 0) store.add(r.head, null)
  let old = new Plain()
  let delta: Fact[] = []
  let stratum = 0
  let round = 0
  const history: { stratum: number; round: number; derived: number }[] = []
  while (stratum < p.strata.length) {
    const inStratum = (pred: string): boolean => stratumOf.get(pred) === stratum
    const derived: { fact: Fact; d: { rule: number; premises: readonly Fact[]; round: number } }[] = []
    const seen = new Set<string>()
    const holds = (f: Fact): boolean => store.keys.has(termToString(f))
    const deltaStore = new Plain()
    for (const f of delta) deltaStore.add(f, null)
    for (const { rule, index, order } of rules.filter((r) => r.k === stratum)) {
      const recursive = rule.body.flatMap((l, i) => (l.kind === 'pos' && inStratum(indicator(l.atom)) ? [i] : []))
      const emit = (b: Map<string, Fact>, premises: readonly Fact[]): void => {
        const fact = instantiate(rule.head, b)
        const key = termToString(fact)
        if (store.keys.has(key) || seen.has(key)) return
        seen.add(key)
        derived.push({ fact, d: { rule: index, premises: [...premises], round: round + 1 } })
      }
      if (method === 'naive' || round === 0) joinRule(rule, order, (_, pred) => store.get(pred), holds, emit)
      else {
        for (const j of recursive) {
          const source = (i: number, pred: string): readonly Fact[] =>
            !inStratum(pred)
              ? store.get(pred)
              : i === j
                ? deltaStore.get(pred)
                : i < j
                  ? store.get(pred)
                  : old.get(pred)
          joinRule(rule, order, source, holds, emit)
        }
      }
    }
    const next = new Plain()
    for (const pred of p.strata[stratum] ?? []) for (const f of store.get(pred)) next.add(f, null)
    old = next
    for (const { fact, d } of derived) store.add(fact, d)
    delta = derived.map((x) => x.fact)
    round++
    history.push({ stratum, round, derived: delta.length })
    if (delta.length === 0) {
      stratum++
      round = 0
    }
  }
  return {
    model: [...store.byPred].map(([pred, fs]) => [pred, fs.map((f) => termToString(f))]),
    derivations: [...store.derivations].map(([k, d]) => [k, d.rule, d.round, d.premises.map((f) => termToString(f))]),
    history,
    facts: store.keys.size,
  }
}

interface Summary {
  readonly model: (string | string[])[][]
  readonly derivations: (string | number | string[])[][]
  readonly history: readonly { stratum: number; round: number; derived: number }[]
  readonly facts: number
}

const summary = (r: DatalogResult): Summary => ({
  model: [...r.model].map(([pred, fs]) => [pred, fs.map((f) => termToString(f))]),
  derivations: [...r.derivations].map(([k, d]) => [k, d.rule, d.round, d.premises.map((f) => termToString(f))]),
  history: r.history,
  facts: r.facts,
})

/** Random facts over e/2 and n/1 with constants 0..4, plus rules drawn from a pool (some recursive, some negated). */
const RULES = [
  'p(X, Y) :- e(X, Y).',
  'p(X, Z) :- p(X, Y), e(Y, Z).',
  'p(X, Z) :- p(X, Y), p(Y, Z).',
  'q(X) :- n(X), not r(X).',
  'r(X) :- e(X, X).',
  'r(Y) :- e(_, Y), n(Y).',
  's(X, Y) :- p(X, Y), not p(Y, X).',
  't(X) :- n(X), n(Y), X < Y.',
  'u(X) :- q(X), t(X).',
  'v(X, Y) :- e(X, Y), X \\= Y, not s(X, Y).',
]

const program = fc
  .record({
    edges: fc.array(fc.tuple(fc.integer({ min: 0, max: 4 }), fc.integer({ min: 0, max: 4 })), { maxLength: 12 }),
    nodes: fc.array(fc.integer({ min: 0, max: 4 }), { maxLength: 4 }),
    rules: fc.subarray(RULES, { minLength: 1 }),
  })
  .map(
    ({ edges, nodes, rules }) =>
      `${edges.map(([a, b]) => `e(${a}, ${b}).`).join(' ')} ${nodes.map((n) => `n(${n}).`).join(' ')} ${rules.join(' ')}`,
  )

/** Facts over w/2 with atoms, integers and floats (1 and 1.0 are different constants), and rules that use constants. */
const RICH_RULES = [
  'p(X, Y) :- w(X, Y).',
  'q(X) :- w(X, 1).',
  'r(X) :- w(X, 1.0).',
  's(X, Y) :- w(X, V), w(Y, V), X \\= Y.',
  't(X) :- w(a, X).',
  'u(X, X) :- w(X, _).',
  'v(X) :- w(X, c), not q(X).',
  'x(Y) :- t(X), w(Y, X).',
  'y(X, Y) :- p(X, Y), p(Y, X).',
  'z(X) :- y(X, _), w(X, 2).',
  'link(X, Y) :- w(X, Y).',
  'link(X, Z) :- link(X, Y), w(Y, Z).',
  'same(X) :- link(X, X).',
  'm(X, Y) :- w(X, Y), w(Y, X), not same(X).',
]

const richProgram = fc
  .record({
    facts: fc.array(
      fc.tuple(fc.constantFrom('a', 'b', 'c', '1', '2', '1.5'), fc.constantFrom('a', 'b', 'c', '1', '2', '1.0', '1.5')),
      {
        minLength: 1,
        maxLength: 12,
      },
    ),
    rules: fc.subarray(RICH_RULES, { minLength: 1 }),
  })
  .map(({ facts, rules }) => `${facts.map(([a, b]) => `w(${a}, ${b}).`).join(' ')} ${rules.join(' ')}`)

const chain = (n: number): string => Array.from({ length: n }, (_, i) => `e(${i}, ${i + 1}).`).join(' ')

const TC = ' path(X, Y) :- e(X, Y). path(X, Z) :- path(X, Y), e(Y, Z).'

const PROGRAMS: Record<string, string> = {
  chain8: chain(8) + TC,
  chain12right: `${chain(12)} path(X, Y) :- e(X, Y). path(X, Z) :- e(X, Y), path(Y, Z).`,
  chain10nonlinear: `${chain(10)} path(X, Y) :- e(X, Y). path(X, Z) :- path(X, Y), path(Y, Z).`,
  tree: 'par(a,b). par(a,c). par(b,d). par(b,e). par(c,f). par(c,g). par(d,h). par(e,i). par(f,j). par(g,k). anc(X, Y) :- par(X, Y). anc(X, Z) :- par(X, Y), anc(Y, Z). sib(X, Y) :- par(P, X), par(P, Y), X \\= Y.',
  cyclic:
    'e(1,2). e(2,3). e(3,1). e(3,4). e(4,5). e(5,4). e(6,6). r(X,Y) :- e(X,Y). r(X,Z) :- r(X,Y), e(Y,Z). cyc(X) :- r(X,X). acyc(X) :- e(X,_), not cyc(X). acyc(X) :- e(_,X), not cyc(X).',
  sameGeneration:
    'par(a,b). par(a,c). par(b,d). par(b,e). par(c,f). par(c,g). par(d,h). par(e,i). par(f,j). par(g,k). person(X) :- par(X,_). person(X) :- par(_,X). sg(X, X) :- person(X). sg(X, Y) :- par(XP, X), sg(XP, YP), par(YP, Y).',
  mixed:
    'n(1). n(2). n(3). n(1.0). n(2.5). w(a, 1). w(a, 2). w(b, 1). w(c, 3). big(X) :- n(X), X > 1. same(X, Y) :- w(X, V), w(Y, V), X \\= Y. one(X) :- w(X, 1), not w(X, 2). eqn(X) :- n(X), X = 1. pair(X, X) :- w(X, _). cst(X) :- w(X, 1), w(b, 1). anon(X) :- w(X, _), w(_, 3).',
  ordering:
    'e(c,a). e(b,c). e(a,b). e(a,c). e(b,a). r(X,Y) :- e(X,Y). r(X,Z) :- r(X,Y), r(Y,Z). t(X,Y,Z) :- r(X,Y), r(Y,Z), r(Z,X).',
  strata:
    'a(1). a(2). a(3). a(4). b(2). b(4). c(X) :- a(X), not b(X). d(X) :- c(X), X > 1. e(X) :- a(X), not d(X). f(X) :- e(X), c(X). g(X, Y) :- a(X), a(Y), X < Y, not b(X).',
  underscoreHead: 'q(a). q(b). p(_X) :- q(a). s(X, _Y) :- q(X).',
}

describe('indexed Datalog evaluation against the text-keyed scan it replaced', () => {
  for (const [name, src] of Object.entries(PROGRAMS)) {
    it(`gives the same model, derivations and rounds on ${name}, naive and semi-naive`, () => {
      for (const method of ['naive', 'semi-naive'] as const) {
        expect(summary(evaluateDatalog(src, { method }))).toEqual(referenceEvaluate(src, method))
      }
    })
  }

  it('does so for random programs over e/2 and n/1', () => {
    fc.assert(
      fc.property(program, (src) => {
        for (const method of ['naive', 'semi-naive'] as const) {
          expect(summary(evaluateDatalog(src, { method }))).toEqual(referenceEvaluate(src, method))
        }
      }),
      { numRuns: 200 },
    )
  })

  it('does so for programs with constants in the bodies, repeated variables, 1 against 1.0 and negation', () => {
    fc.assert(
      fc.property(richProgram, (src) => {
        for (const method of ['naive', 'semi-naive'] as const) {
          expect(summary(evaluateDatalog(src, { method }))).toEqual(referenceEvaluate(src, method))
        }
      }),
      { numRuns: 200 },
    )
  })
})

// The lines below were written by the engine before the index (facts keyed by text, relations scanned).
describe('the order of the model and of the derivations on small programs (pinned)', () => {
  const lines = (r: DatalogResult): { model: string[][]; derivations: string[]; rounds: string } => ({
    model: [...r.model].map(([p, fs]) => [p, fs.map((f) => termToString(f)).join(' ')]),
    derivations: [...r.derivations].map(
      ([k, d]) => `${k} <- r${d.rule}@${d.round} [${d.premises.map((f) => termToString(f)).join(' ')}]`,
    ),
    rounds: r.history.map((h) => `${h.stratum}:${h.round}:${h.derived}`).join(' '),
  })

  it('chain of four edges', () => {
    expect(lines(evaluateDatalog(chain(4) + TC))).toEqual({
      model: [
        ['e/2', 'e(0,1) e(1,2) e(2,3) e(3,4)'],
        [
          'path/2',
          'path(0,1) path(1,2) path(2,3) path(3,4) path(0,2) path(1,3) path(2,4) path(0,3) path(1,4) path(0,4)',
        ],
      ],
      derivations: [
        'path(0,1) <- r4@1 [e(0,1)]',
        'path(1,2) <- r4@1 [e(1,2)]',
        'path(2,3) <- r4@1 [e(2,3)]',
        'path(3,4) <- r4@1 [e(3,4)]',
        'path(0,2) <- r5@2 [path(0,1) e(1,2)]',
        'path(1,3) <- r5@2 [path(1,2) e(2,3)]',
        'path(2,4) <- r5@2 [path(2,3) e(3,4)]',
        'path(0,3) <- r5@3 [path(0,2) e(2,3)]',
        'path(1,4) <- r5@3 [path(1,3) e(3,4)]',
        'path(0,4) <- r5@4 [path(0,3) e(3,4)]',
      ],
      rounds: '0:1:4 0:2:3 0:3:2 0:4:1 0:5:0',
    })
  })

  it('a tree with ancestors and siblings', () => {
    const src =
      'par(a,b). par(a,c). par(b,d). par(b,e). par(c,f). anc(X, Y) :- par(X, Y). anc(X, Z) :- par(X, Y), anc(Y, Z). sib(X, Y) :- par(P, X), par(P, Y), X \\= Y.'
    expect(lines(evaluateDatalog(src))).toEqual({
      model: [
        ['par/2', 'par(a,b) par(a,c) par(b,d) par(b,e) par(c,f)'],
        ['anc/2', 'anc(a,b) anc(a,c) anc(b,d) anc(b,e) anc(c,f) anc(a,d) anc(a,e) anc(a,f)'],
        ['sib/2', 'sib(b,c) sib(c,b) sib(d,e) sib(e,d)'],
      ],
      derivations: [
        'anc(a,b) <- r5@1 [par(a,b)]',
        'anc(a,c) <- r5@1 [par(a,c)]',
        'anc(b,d) <- r5@1 [par(b,d)]',
        'anc(b,e) <- r5@1 [par(b,e)]',
        'anc(c,f) <- r5@1 [par(c,f)]',
        'sib(b,c) <- r7@1 [par(a,b) par(a,c)]',
        'sib(c,b) <- r7@1 [par(a,c) par(a,b)]',
        'sib(d,e) <- r7@1 [par(b,d) par(b,e)]',
        'sib(e,d) <- r7@1 [par(b,e) par(b,d)]',
        'anc(a,d) <- r6@2 [par(a,b) anc(b,d)]',
        'anc(a,e) <- r6@2 [par(a,b) anc(b,e)]',
        'anc(a,f) <- r6@2 [par(a,c) anc(c,f)]',
      ],
      rounds: '0:1:9 0:2:3 0:3:0',
    })
  })

  it('a cycle with stratified negation', () => {
    const src =
      'e(1,2). e(2,3). e(3,1). e(3,4). r(X,Y) :- e(X,Y). r(X,Z) :- r(X,Y), e(Y,Z). cyc(X) :- r(X,X). acyc(X) :- e(X,_), not cyc(X). acyc(X) :- e(_,X), not cyc(X).'
    expect(lines(evaluateDatalog(src))).toEqual({
      model: [
        ['e/2', 'e(1,2) e(2,3) e(3,1) e(3,4)'],
        ['r/2', 'r(1,2) r(2,3) r(3,1) r(3,4) r(1,3) r(2,1) r(2,4) r(3,2) r(1,1) r(1,4) r(2,2) r(3,3)'],
        ['cyc/1', 'cyc(1) cyc(2) cyc(3)'],
        ['acyc/1', 'acyc(4)'],
      ],
      derivations: [
        'r(1,2) <- r4@1 [e(1,2)]',
        'r(2,3) <- r4@1 [e(2,3)]',
        'r(3,1) <- r4@1 [e(3,1)]',
        'r(3,4) <- r4@1 [e(3,4)]',
        'r(1,3) <- r5@2 [r(1,2) e(2,3)]',
        'r(2,1) <- r5@2 [r(2,3) e(3,1)]',
        'r(2,4) <- r5@2 [r(2,3) e(3,4)]',
        'r(3,2) <- r5@2 [r(3,1) e(1,2)]',
        'r(1,1) <- r5@3 [r(1,3) e(3,1)]',
        'r(1,4) <- r5@3 [r(1,3) e(3,4)]',
        'r(2,2) <- r5@3 [r(2,1) e(1,2)]',
        'r(3,3) <- r5@3 [r(3,2) e(2,3)]',
        'cyc(1) <- r6@4 [r(1,1)]',
        'cyc(2) <- r6@4 [r(2,2)]',
        'cyc(3) <- r6@4 [r(3,3)]',
        'acyc(4) <- r8@1 [e(3,4)]',
      ],
      rounds: '0:1:4 0:2:4 0:3:4 0:4:3 0:5:0 1:1:1 1:2:0',
    })
  })

  it('same generation, where a rule joins three relations', () => {
    const src =
      'par(a,b). par(a,c). par(b,d). par(c,e). person(X) :- par(X,_). person(X) :- par(_,X). sg(X, X) :- person(X). sg(X, Y) :- par(XP, X), sg(XP, YP), par(YP, Y).'
    expect(lines(evaluateDatalog(src))).toEqual({
      model: [
        ['par/2', 'par(a,b) par(a,c) par(b,d) par(c,e)'],
        ['person/1', 'person(a) person(b) person(c) person(d) person(e)'],
        ['sg/2', 'sg(a,a) sg(b,b) sg(c,c) sg(d,d) sg(e,e) sg(b,c) sg(c,b) sg(d,e) sg(e,d)'],
      ],
      derivations: [
        'person(a) <- r4@1 [par(a,b)]',
        'person(b) <- r4@1 [par(b,d)]',
        'person(c) <- r4@1 [par(c,e)]',
        'person(d) <- r5@1 [par(b,d)]',
        'person(e) <- r5@1 [par(c,e)]',
        'sg(a,a) <- r6@2 [person(a)]',
        'sg(b,b) <- r6@2 [person(b)]',
        'sg(c,c) <- r6@2 [person(c)]',
        'sg(d,d) <- r6@2 [person(d)]',
        'sg(e,e) <- r6@2 [person(e)]',
        'sg(b,c) <- r7@3 [par(a,b) sg(a,a) par(a,c)]',
        'sg(c,b) <- r7@3 [par(a,c) sg(a,a) par(a,b)]',
        'sg(d,e) <- r7@4 [par(b,d) sg(b,c) par(c,e)]',
        'sg(e,d) <- r7@4 [par(c,e) sg(c,b) par(b,d)]',
      ],
      rounds: '0:1:5 0:2:5 0:3:2 0:4:2 0:5:0',
    })
  })

  it('constants, repeated variables, comparisons, 1 against 1.0 and a negation', () => {
    const src =
      'n(1). n(2). n(1.0). w(a, 1). w(b, 1). w(a, 2). same(X, Y) :- w(X, V), w(Y, V), X \\= Y. one(X) :- w(X, 1), not w(X, 2). eqn(X) :- n(X), X = 1. pair(X, X) :- w(X, _). big(X) :- n(X), X > 1.'
    expect(lines(evaluateDatalog(src))).toEqual({
      model: [
        ['n/1', 'n(1) n(2) n(1.0)'],
        ['w/2', 'w(a,1) w(b,1) w(a,2)'],
        ['same/2', 'same(a,b) same(b,a)'],
        ['eqn/1', 'eqn(1)'],
        ['pair/2', 'pair(a,a) pair(b,b)'],
        ['big/1', 'big(2)'],
        ['one/1', 'one(b)'],
      ],
      derivations: [
        'same(a,b) <- r6@1 [w(a,1) w(b,1)]',
        'same(b,a) <- r6@1 [w(b,1) w(a,1)]',
        'eqn(1) <- r8@1 [n(1)]',
        'pair(a,a) <- r9@1 [w(a,1)]',
        'pair(b,b) <- r9@1 [w(b,1)]',
        'big(2) <- r10@1 [n(2)]',
        'one(b) <- r7@1 [w(b,1)]',
      ],
      rounds: '0:1:6 0:2:0 1:1:1 1:2:0',
    })
  })
})

describe('evaluation at a size where scanning every fact per join would be slow', () => {
  it('closes a chain of 200 edges (20,100 paths) and explains a path from the derivations', () => {
    const n = 200
    const r = evaluateDatalog(chain(n) + TC)
    expect(r.model.get('path/2')?.length).toBe((n * (n + 1)) / 2)
    expect(r.rounds).toBe(n + 1)
    expect(r.facts).toBe(n + (n * (n + 1)) / 2)
    expect(r.derivations.get(`path(0,${n})`)?.premises.map((f) => termToString(f))).toEqual([
      `path(0,${n - 1})`,
      `e(${n - 1},${n})`,
    ])
    expect(derivationTree(r, `path(0,${n})`).nodes.length).toBeGreaterThan(60)
  })

  it('answers the derivations of a result lazily and the same way each time', () => {
    const r = evaluateDatalog(chain(3) + TC)
    expect(r.derivations).toBe(r.derivations)
    expect([...r.derivations.keys()]).toEqual([
      'path(0,1)',
      'path(1,2)',
      'path(2,3)',
      'path(0,2)',
      'path(1,3)',
      'path(0,3)',
    ])
  })
})
