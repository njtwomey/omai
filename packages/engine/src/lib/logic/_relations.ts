// Relations and joins shared by bottom-up Datalog evaluation and answer-set grounding: a fact store, matching of atoms
// against facts, rule bodies evaluated left to right with negations and comparisons as soon as they are ground. The
// store knows a fact by the interned constants of its arguments (not by its printed text) and keeps, for each
// predicate and each argument position a join asks about, an index from a constant to the facts that have it there, so
// a body atom whose argument is already bound reads the facts that can match instead of every fact of the predicate.
import { OmaiError } from '../base/index.ts'
import type { DatalogLiteral, DatalogRule, Derivation, Fact } from './datalog.ts'
import { compareTerms, indicator, type Term, termToString, termVariables } from './terms.ts'

/** The text of a fact: its identity in answer-set programs and the key of a derivation in a result. */
export const factKey = (f: Fact): string => termToString(f)

/** A run of an insertion-ordered fact array: `facts[from]` up to, not including, `facts[to]`. */
export interface Slice {
  readonly facts: readonly Fact[]
  readonly from: number
  readonly to: number
}

/** The facts of one predicate (all, or those inserted within a range) as a join reads them. */
export interface Relation {
  /**
   * The facts that can match an atom under the bindings so far, in insertion order: those with the atom's first bound
   * argument at its position (a constant, or a variable already bound), or all of them when none is bound.
   */
  select(atom: Term, b: Bindings): Slice
}

interface Bucket {
  readonly facts: Fact[]
  /** The position of each fact in its predicate's insertion order, ascending. */
  readonly ords: number[]
}

interface PredFacts {
  readonly facts: Fact[]
  /** The index of each argument position asked about so far: constant id to the facts that have it there. */
  readonly columns: (Map<number, Bucket> | undefined)[]
}

const NO_FACTS: Slice = { facts: [], from: 0, to: 0 }

// The first position in an ascending array whose value is at least `x`.
function lowerBound(a: readonly number[], x: number): number {
  let lo = 0
  let hi = a.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if ((a[mid] as number) < x) lo = mid + 1
    else hi = mid
  }
  return lo
}

/**
 * Ground facts by predicate, in insertion order, with the first derivation of each derived fact. A fact is known by its
 * predicate and the interned constants of its arguments; `has` and `add` do not print terms. `derivations` is keyed by
 * the facts' text, built when first read.
 */
export class Store {
  readonly byPred: Map<string, Fact[]> = new Map()
  private readonly preds: Map<string, PredFacts> = new Map()
  private readonly known: Set<string> = new Set()
  private readonly derived: { readonly fact: Fact; readonly d: Derivation }[] = []
  private text: Map<string, Derivation> | null = null
  // Each distinct constant gets a number: an atom or functor by name, a variable by name, a number by value, a
  // compound by its own key (arguments that are compounds do not occur in Datalog, but the store does not rely on it).
  private nextId = 0
  private readonly atoms = new Map<string, number>()
  private readonly vars = new Map<string, number>()
  private readonly ints = new Map<number, number>()
  private readonly floats = new Map<number, number>()
  private readonly compounds = new Map<string, number>()

  private intern<K>(table: Map<K, number>, key: K): number {
    let id = table.get(key)
    if (id === undefined) {
      id = this.nextId++
      table.set(key, id)
    }
    return id
  }

  /** The number of a constant (or compound) term: the same for terms that are identical, different otherwise. */
  id(t: Term): number {
    switch (t.kind) {
      case 'atom':
        return this.intern(this.atoms, t.name)
      case 'var':
        return this.intern(this.vars, t.name)
      case 'num':
        return t.float ? this.intern(this.floats, t.value) : this.intern(this.ints, t.value)
      case 'compound':
        return this.intern(this.compounds, this.keyOf(t))
    }
  }

  /** The identity of a fact in this store: its functor, arity and the numbers of its arguments. */
  keyOf(f: Fact): string {
    if (f.kind !== 'compound') return String(this.id(f))
    let key = `${this.intern(this.atoms, f.functor)}/${f.args.length}`
    for (const a of f.args) key += `,${this.id(a)}`
    return key
  }

  has(f: Fact): boolean {
    return this.known.has(this.keyOf(f))
  }

  hasKey(key: string): boolean {
    return this.known.has(key)
  }

  /** Add a fact (with its derivation, null for a given one); false when it is already there. */
  add(f: Fact, d: Derivation | null, key: string = this.keyOf(f)): boolean {
    if (this.known.has(key)) return false
    this.known.add(key)
    const p = indicator(f)
    let rel = this.preds.get(p)
    if (rel === undefined) {
      rel = { facts: [], columns: [] }
      this.preds.set(p, rel)
      this.byPred.set(p, rel.facts)
    }
    const ord = rel.facts.length
    rel.facts.push(f)
    if (f.kind === 'compound') {
      rel.columns.forEach((column, pos) => {
        if (column === undefined) return
        const bucket = this.bucket(column, this.id(f.args[pos] as Term))
        bucket.facts.push(f)
        bucket.ords.push(ord)
      })
    }
    if (d !== null) {
      this.derived.push({ fact: f, d })
      this.text = null
    }
    return true
  }

  get(p: string): readonly Fact[] {
    return this.byPred.get(p) ?? []
  }

  get size(): number {
    return this.known.size
  }

  /** The first derivation of every derived fact, by the fact's text, in the order the facts were added. */
  get derivations(): Map<string, Derivation> {
    this.text ??= new Map(this.derived.map(({ fact, d }) => [factKey(fact), d]))
    return this.text
  }

  /**
   * The facts of a predicate inserted at positions `from` up to `to` (default all), for a join to read through its
   * index. The view reads the store as it is when it is used, so it is for the rounds of an evaluation, where facts are
   * added only between joins.
   */
  view(pred: string, from = 0, to: number = Number.POSITIVE_INFINITY): Relation {
    const rel = this.preds.get(pred)
    if (rel === undefined) return { select: () => NO_FACTS }
    return { select: (atom, b) => this.select(rel, atom, b, from, to) }
  }

  private bucket(column: Map<number, Bucket>, id: number): Bucket {
    let bucket = column.get(id)
    if (bucket === undefined) {
      bucket = { facts: [], ords: [] }
      column.set(id, bucket)
    }
    return bucket
  }

  // The index of an argument position, built from the facts so far the first time it is asked for.
  private column(rel: PredFacts, pos: number): Map<number, Bucket> {
    let column = rel.columns[pos]
    if (column === undefined) {
      column = new Map()
      rel.columns[pos] = column
      rel.facts.forEach((f, ord) => {
        const bucket = this.bucket(
          column as Map<number, Bucket>,
          this.id((f as Extract<Fact, { kind: 'compound' }>).args[pos] as Term),
        )
        bucket.facts.push(f)
        bucket.ords.push(ord)
      })
    }
    return column
  }

  private select(rel: PredFacts, atom: Term, b: Bindings, from: number, to: number): Slice {
    const end = Math.min(to, rel.facts.length)
    if (atom.kind === 'compound') {
      for (let pos = 0; pos < atom.args.length; pos++) {
        const p = atom.args[pos] as Term
        const bound = p.kind !== 'var' ? p : p.name === '_' || p.name.startsWith('_G') ? undefined : b.get(p.name)
        if (bound === undefined) continue
        const bucket = this.column(rel, pos).get(this.id(bound))
        if (bucket === undefined) return NO_FACTS
        return {
          facts: bucket.facts,
          from: from === 0 ? 0 : lowerBound(bucket.ords, from),
          to: end === rel.facts.length ? bucket.ords.length : lowerBound(bucket.ords, end),
        }
      }
    }
    return { facts: rel.facts, from, to: end }
  }
}

/** Variable bindings during a join. */
export type Bindings = Map<string, Term>

/** Match an atom against a ground fact, extending bindings (anonymous variables match anything). */
export function match(pattern: Term, fact: Fact, b: Bindings): Bindings | null {
  if (pattern.kind === 'atom') return fact.kind === 'atom' && fact.name === pattern.name ? b : null
  if (pattern.kind !== 'compound' || fact.kind !== 'compound') return null
  if (fact.functor !== pattern.functor || fact.args.length !== pattern.args.length) return null
  let out: Bindings | null = null
  for (let i = 0; i < pattern.args.length; i++) {
    const p = pattern.args[i] as Term
    const x = fact.args[i] as Term
    if (p.kind === 'var') {
      if (p.name === '_' || p.name.startsWith('_G')) continue
      const cur = (out ?? b).get(p.name)
      if (cur === undefined) {
        out ??= new Map(b)
        out.set(p.name, x)
      } else if (compareTerms(cur, x) !== 0) return null
    } else if (compareTerms(p, x) !== 0) return null
  }
  return out ?? b
}

/** Apply bindings to a term. */
export function instantiate(t: Term, b: Bindings): Term {
  if (t.kind === 'var') return b.get(t.name) ?? t
  if (t.kind !== 'compound') return t
  return { kind: 'compound', functor: t.functor, args: t.args.map((a) => instantiate(a, b)) }
}

/** Evaluate a built-in comparison of ground terms. */
export function compare(op: string, x: Term, y: Term): boolean {
  if (op === '=' || op === '==') return compareTerms(x, y) === 0
  if (op === '\\=' || op === '\\==') return compareTerms(x, y) !== 0
  if (op.startsWith('@')) {
    const c = compareTerms(x, y)
    return op === '@<' ? c < 0 : op === '@>' ? c > 0 : op === '@=<' ? c <= 0 : c >= 0
  }
  if (x.kind !== 'num' || y.kind !== 'num') {
    throw new OmaiError('value', `datalog: ${op} compares numbers, got ${termToString(x)} and ${termToString(y)}`)
  }
  return op === '<'
    ? x.value < y.value
    : op === '>'
      ? x.value > y.value
      : op === '=<'
        ? x.value <= y.value
        : x.value >= y.value
}

/**
 * The order in which a rule's body literals are evaluated: positive literals as written, each negation or comparison
 * as soon as its variables are bound.
 */
export function evaluationOrder(rule: DatalogRule): number[] {
  const order: number[] = []
  const bound = new Set<string>()
  const pending = rule.body.map((l, i) => ({ l, i })).filter(({ l }) => l.kind !== 'pos')
  const ready = (l: DatalogLiteral): boolean =>
    termVariables(l.kind === 'neg' ? l.atom : l.kind === 'cmp' ? [l.left, l.right] : l.atom).every(
      (v) => bound.has(v.name) || v.name.startsWith('_'),
    )
  const flush = (): void => {
    for (let k = 0; k < pending.length; ) {
      const x = pending[k] as { l: DatalogLiteral; i: number }
      if (ready(x.l)) {
        order.push(x.i)
        pending.splice(k, 1)
      } else k++
    }
  }
  flush()
  rule.body.forEach((l, i) => {
    if (l.kind !== 'pos') return
    order.push(i)
    for (const v of termVariables(l.atom)) bound.add(v.name)
    flush()
  })
  for (const x of pending) order.push(x.i)
  return order
}

/**
 * Evaluate a rule body with a chosen source relation per positive literal (the facts as an array, scanned in order, or a
 * {@link Relation} that picks the facts by the arguments already bound); `holds` decides negated atoms (a negation
 * succeeds when its atom does not hold). `emit` receives each solution's bindings, positive premises and negated atoms.
 */
export function joinRule(
  rule: DatalogRule,
  order: readonly number[],
  source: (literal: number, pred: string) => readonly Fact[] | Relation,
  holds: (f: Fact) => boolean,
  emit: (b: Bindings, premises: readonly Fact[], negated: readonly Fact[]) => void,
): void {
  const premises: Fact[] = []
  const negated: Fact[] = []
  // The source of each positive literal, asked for once per join: it does not change while the join runs.
  const sources: (readonly Fact[] | Relation | undefined)[] = []
  const go = (k: number, b: Bindings): void => {
    if (k === order.length) {
      emit(b, premises, negated)
      return
    }
    const i = order[k] as number
    const l = rule.body[i] as DatalogLiteral
    if (l.kind === 'pos') {
      let src = sources[i]
      if (src === undefined) {
        src = source(i, indicator(l.atom))
        sources[i] = src
      }
      const { facts, from, to } = 'select' in src ? src.select(l.atom, b) : { facts: src, from: 0, to: src.length }
      for (let j = from; j < to; j++) {
        const f = facts[j] as Fact
        const nb = match(l.atom, f, b)
        if (nb === null) continue
        premises.push(f)
        go(k + 1, nb)
        premises.pop()
      }
    } else if (l.kind === 'neg') {
      const a = instantiate(l.atom, b)
      if (holds(a)) return
      negated.push(a)
      go(k + 1, b)
      negated.pop()
    } else if (compare(l.op, instantiate(l.left, b), instantiate(l.right, b))) go(k + 1, b)
  }
  go(0, new Map())
}
