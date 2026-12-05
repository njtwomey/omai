import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { evaluationOrder, instantiate, joinRule } from './_relations.ts'
import {
  type DatalogResult,
  datalog,
  evaluateDatalog,
  type Fact,
  groundProgram,
  indicator,
  isStableModel,
  normalProgram,
  stableModels,
  termToString,
} from './index.ts'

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
    edges: fc.array(fc.tuple(fc.integer({ min: 0, max: 4 }), fc.integer({ min: 0, max: 4 })), { maxLength: 9 }),
    nodes: fc.array(fc.integer({ min: 0, max: 4 }), { maxLength: 4 }),
    rules: fc.subarray(RULES, { minLength: 1 }),
  })
  .map(
    ({ edges, nodes, rules }) =>
      `${edges.map(([a, b]) => `e(${a}, ${b}).`).join(' ')} ${nodes.map((n) => `n(${n}).`).join(' ')} ${rules.join(' ')}`,
  )

const sortedModel = (src: string, method: 'naive' | 'semi-naive'): string[] => {
  const r = evaluateDatalog(src, { method })
  return [...r.model.values()].flatMap((fs) => fs.map((f) => JSON.stringify(f))).sort()
}

describe('Datalog properties', () => {
  it('semi-naive evaluation reaches the naive fixpoint in the same rounds', () => {
    fc.assert(
      fc.property(program, (src) => {
        expect(sortedModel(src, 'semi-naive')).toEqual(sortedModel(src, 'naive'))
        const a = evaluateDatalog(src, { method: 'naive' }).history
        const b = evaluateDatalog(src, { method: 'semi-naive' }).history
        expect(b).toEqual(a)
      }),
      { numRuns: 150 },
    )
  })

  it('the perfect model of a stratified program is its unique answer set', () => {
    fc.assert(
      fc.property(program, (src) => {
        const r = evaluateDatalog(src)
        const model = [...r.model.values()].flatMap((fs) => fs.map((f) => termToString(f))).sort()
        // Guess and check is exponential in the negated ground atoms: only small instances are compared.
        const negated = new Set(groundProgram(normalProgram(src)).flatMap((g) => g.negative))
        fc.pre(negated.size <= 10)
        const asp = stableModels(src, { maxGuessAtoms: 10 })
        expect(asp.models.length).toBe(1)
        expect(asp.models[0]).toEqual(model)
      }),
      { numRuns: 60 },
    )
  })
})

/** Small ground normal programs over atoms a..d. */
const groundRules = fc.array(
  fc.record({
    head: fc.constantFrom('a', 'b', 'c', 'd', ''),
    pos: fc.subarray(['a', 'b', 'c', 'd'], { maxLength: 2 }),
    neg: fc.subarray(['a', 'b', 'c', 'd'], { maxLength: 2 }),
  }),
  { minLength: 1, maxLength: 6 },
)

describe('answer set properties', () => {
  it('guess and check finds exactly the sets that pass the stability check', () => {
    fc.assert(
      fc.property(groundRules, (rules) => {
        const text = rules
          .map((r) => {
            const body = [...r.pos, ...r.neg.map((x) => `not ${x}`)].join(', ')
            if (r.head === '') return body === '' ? '' : `:- ${body}.`
            return body === '' ? `${r.head}.` : `${r.head} :- ${body}.`
          })
          .join(' ')
        const p = normalProgram(text)
        const found = stableModels(p).models.map((m) => m.join(','))
        const atoms = ['a', 'b', 'c', 'd']
        const brute: string[] = []
        for (let m = 0; m < 16; m++) {
          const set = atoms.filter((_, i) => (m >> i) & 1)
          if (isStableModel(p, set)) brute.push(set.join(','))
        }
        expect(found.sort()).toEqual(brute.sort())
        expect(groundProgram(p).length).toBeLessThanOrEqual(rules.length)
      }),
      { numRuns: 300 },
    )
  })
})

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
      fc.tuple(fc.constantFrom('a', 'b', 'c', 1, 2, 1.5), fc.constantFrom('a', 'b', 'c', 1, 2, '1.0', 1.5)),
      { minLength: 1, maxLength: 10 },
    ),
    rules: fc.subarray(RICH_RULES, { minLength: 1 }),
  })
  .map(({ facts, rules }) => {
    const text = (x: string | number): string => (typeof x === 'number' && Number.isInteger(x) ? `${x}` : String(x))
    return `${facts.map(([a, b]) => `w(${text(a)}, ${text(b)}).`).join(' ')} ${rules.join(' ')}`
  })

describe('indexed Datalog evaluation against the text-keyed scan it replaced', () => {
  it('derives the same facts in the same order with the same derivations, naive and semi-naive', () => {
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
