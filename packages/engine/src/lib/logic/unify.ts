/**
 * Unification: finding a substitution that makes two terms identical, the core operation of resolution and Prolog.
 * Substitutions and their application and composition, Robinson unification with an optional occurs check, a trailed
 * binding store for backtracking search, renaming apart, one-way matching and variant tests, and the Martelli-Montanari
 * rules as a traced algorithm that shows each step.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  type CountSteps,
  channels,
  contractSchema,
  defineContract,
  message,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TraceSchema,
  valueTypes,
} from '../trace/index.ts'
import { type Atom, type Clause, type Compound, type Term, termToString, termVariables, type Var } from './terms.ts'

/**
 * A substitution: variable names bound to terms. Bindings may be triangular (a bound term can mention other bound
 * variables); {@link applySubstitution} resolves them fully.
 *
 * @concept unification
 */
export type Substitution = ReadonlyMap<string, Term>

/**
 * The empty substitution.
 *
 * @example
 * ```ts
 * import { EMPTY_SUBSTITUTION } from 'omai-engine/logic'
 * EMPTY_SUBSTITUTION.size // => 0
 * ```
 */
export const EMPTY_SUBSTITUTION: Substitution = new Map()

/** A store of bindings that unification reads and extends (a substitution map, or the trailing {@link Bindings}). */
export interface BindingStore {
  get(name: string): Term | undefined
  bind(name: string, t: Term): void
}

/**
 * Follow variable bindings from a term until an unbound variable or a non-variable is reached.
 *
 * @param t - The term.
 * @param s - The substitution.
 * @returns The dereferenced term (only its top is resolved).
 * @example
 * ```ts
 * import { parseTerm, termToString, walk } from 'omai-engine/logic'
 * const s = new Map([['X', parseTerm('Y')], ['Y', parseTerm('f(Z)')]])
 * termToString(walk(parseTerm('X'), s)) // => 'f(Z)'
 * ```
 */
export function walk(t: Term, s: Substitution | BindingStore): Term {
  let cur = t
  while (cur.kind === 'var') {
    const next = s.get(cur.name)
    if (next === undefined) return cur
    cur = next
  }
  return cur
}

/**
 * Apply a substitution to a term, resolving bindings fully (cycles from unification without the occurs check are
 * written as the variable itself at the point of recurrence). Subterms the substitution leaves unchanged are shared
 * with the input. The walk follows the last argument of each compound in a loop, so a list of any length (a spine of
 * 40,000 cells, say) does not deepen the call stack: only the nesting of the other arguments does.
 *
 * @param t - The term.
 * @param s - The substitution.
 * @returns The instantiated term.
 * @example
 * ```ts
 * import { applySubstitution, parseTerm, termToString } from 'omai-engine/logic'
 * termToString(applySubstitution(parseTerm('p(X, Y)'), new Map([['X', parseTerm('Y')], ['Y', parseTerm('a')]]))) // => 'p(a,a)'
 * ```
 */
export function applySubstitution(t: Term, s: Substitution | BindingStore): Term {
  const active = new Set<string>()
  // The variables made active, innermost last; each `go` removes what it added when its chain is done.
  const opened: string[] = []
  const go = (x: Term): Term => {
    if (x.kind === 'atom' || x.kind === 'num') return x
    const base = opened.length
    // The compounds met along the last argument, outermost last: each with the rebuilt copy of its other arguments
    // (null while none changed). Variables stay active until the whole chain is done, as they would in a recursion.
    let above: Frame | null = null
    let result: Term = x
    for (;;) {
      while (result.kind === 'var') {
        const b = s.get(result.name)
        if (b === undefined || active.has(result.name)) break
        active.add(result.name)
        opened.push(result.name)
        result = b
      }
      if (result.kind !== 'compound' || result.args.length === 0) break
      const cell: Compound = result
      const args = cell.args
      const last = args.length - 1
      let out: Term[] | null = null
      for (let i = 0; i < last; i++) {
        const a = args[i] as Term
        const r = go(a)
        if (out === null) {
          if (r === a) continue
          out = args.slice()
        }
        out[i] = r
      }
      const tail = args[last] as Term
      above = { cell, out, above }
      result = tail
    }
    for (let f = above; f !== null; f = f.above) {
      const c = f.cell
      const last = c.args.length - 1
      let out = f.out
      if (out === null) {
        if (result === c.args[last]) {
          result = c
          continue
        }
        out = c.args.slice()
      }
      out[last] = result
      result = { kind: 'compound', functor: c.functor, args: out }
    }
    while (opened.length > base) active.delete(opened.pop() as string)
    return result
  }
  return go(t)
}

/** One compound met along the last-argument chain of {@link applySubstitution}, with the one before it. */
interface Frame {
  readonly cell: Compound
  readonly out: Term[] | null
  readonly above: Frame | null
}

/** A ground term a {@link Bindings} made from a compound, and for how long that holds. */
interface Resolved {
  readonly result: Term
  /** The height of the trail when the result was made, and the stamp of the entry on top of it then (0: forever). */
  readonly top: number
  readonly stamp: number
}

/** One compound met along the last-argument chain of {@link Bindings.resolveShared}. */
interface SharedFrame {
  readonly cell: Compound
  readonly out: Term[] | null
  /** Whether the arguments before the last, as resolved, have no variable. */
  readonly ground: boolean
  /** Whether the cell was reached through a bound variable (only those are looked up and remembered). */
  readonly hopped: boolean
  readonly above: SharedFrame | null
}

/**
 * The term {@link applySubstitutionBounded} writes in place of a part it cut: the atom `...`.
 *
 * @example
 * ```ts
 * import { ELLIPSIS, termToString } from 'omai-engine/logic'
 * termToString(ELLIPSIS) // => '...'
 * ```
 */
export const ELLIPSIS: Atom = { kind: 'atom', name: '...' }

/**
 * Apply a substitution like {@link applySubstitution}, but write at most `budget` nodes (atoms, numbers, variables and
 * compounds of the result), so a goal that carries a long list costs the same as one that carries a short one. The term
 * is written depth first, left to right, and where the budget runs out the rest is cut: a compound is opened only when
 * the budget still covers it and one node for each of its arguments and for each argument still to come in the
 * compounds above it, so every argument shows at least as far as its own top, and what does not fit is the atom
 * {@link ELLIPSIS} (a cut list reads `[1,2,3|...]`). A term that fits comes out exactly as {@link applySubstitution}
 * gives it, subterms shared with the input included.
 *
 * @param t - The term.
 * @param s - The substitution.
 * @param budget - The most nodes to write (at least 1; `Infinity` cuts nothing).
 * @returns The instantiated term, cut where it exceeds the budget.
 * @throws OmaiError with code `value` when the budget is below 1 or not a number.
 * @example
 * ```ts
 * import { applySubstitutionBounded, parseTerm, termToString } from 'omai-engine/logic'
 * const s = new Map([['L', parseTerm('[1,2,3,4,5,6,7,8]')]])
 * termToString(applySubstitutionBounded(parseTerm('len(L, K)'), s, 100)) // => 'len([1,2,3,4,5,6,7,8],K)'
 * termToString(applySubstitutionBounded(parseTerm('len(L, K)'), s, 10)) // => 'len([1,2,3|...],K)'
 * ```
 */
export function applySubstitutionBounded(t: Term, s: Substitution | BindingStore, budget: number): Term {
  if (!(budget >= 1)) throw new OmaiError('value', `applySubstitutionBounded: budget must be at least 1, got ${budget}`)
  const active = new Set<string>()
  const opened: string[] = []
  // Nodes still to write, and the arguments of the compounds opened so far that are still to come (each needs a node).
  let left = budget
  let pending = 0
  const go = (x: Term): Term => {
    const base = opened.length
    let above: Frame | null = null
    let result: Term = x
    for (;;) {
      while (result.kind === 'var') {
        const b = s.get(result.name)
        if (b === undefined || active.has(result.name)) break
        active.add(result.name)
        opened.push(result.name)
        result = b
      }
      if (result.kind !== 'compound' || result.args.length === 0) {
        left -= 1
        break
      }
      const cell: Compound = result
      const args = cell.args
      const last = args.length - 1
      if (left < 2 + last + pending) {
        left -= 1
        result = ELLIPSIS
        break
      }
      left -= 1
      pending += args.length
      let out: Term[] | null = null
      for (let i = 0; i < last; i++) {
        const a = args[i] as Term
        pending -= 1
        const r = go(a)
        if (out === null) {
          if (r === a) continue
          out = args.slice()
        }
        out[i] = r
      }
      pending -= 1
      above = { cell, out, above }
      result = args[last] as Term
    }
    for (let f = above; f !== null; f = f.above) {
      const c = f.cell
      const last = c.args.length - 1
      let out = f.out
      if (out === null) {
        if (result === c.args[last]) {
          result = c
          continue
        }
        out = c.args.slice()
      }
      out[last] = result
      result = { kind: 'compound', functor: c.functor, args: out }
    }
    while (opened.length > base) active.delete(opened.pop() as string)
    return result
  }
  return go(t)
}

/**
 * Whether a variable occurs in a term under a substitution (the occurs check).
 *
 * @param name - The variable's name.
 * @param t - The term.
 * @param s - The substitution (default empty).
 * @returns True when the variable occurs.
 * @example
 * ```ts
 * import { occursIn, parseTerm } from 'omai-engine/logic'
 * [occursIn('X', parseTerm('f(g(X))')), occursIn('X', parseTerm('f(Y)'))] // => [true, false]
 * ```
 */
export function occursIn(name: string, t: Term, s: Substitution | BindingStore = EMPTY_SUBSTITUTION): boolean {
  const stack: Term[] = [t]
  const seen = new Set<string>()
  for (let x = stack.pop(); x !== undefined; x = stack.pop()) {
    const y = walk(x, s)
    if (y.kind === 'var') {
      if (y.name === name) return true
    } else if (y.kind === 'compound') {
      for (const a of y.args) {
        if (a.kind === 'var') {
          if (seen.has(a.name)) continue
          seen.add(a.name)
        }
        stack.push(a)
      }
    }
  }
  return false
}

/** Options of unification. */
export interface UnifyOptions {
  /** Refuse to bind a variable to a term containing it (default false, as in standard Prolog). */
  readonly occursCheck?: boolean
}

// Unify two terms into a store, iteratively with an explicit stack of pairs. Returns false (with the store possibly
// partly extended) on failure. Shared by the persistent `unify` and the trailing `Bindings` of the resolution engine.
function unifyInto(store: BindingStore, a: Term, b: Term, occursCheck: boolean): boolean {
  const stack: Term[] = [a, b]
  while (stack.length > 0) {
    const y = walk(stack.pop() as Term, store)
    const x = walk(stack.pop() as Term, store)
    if (x === y) continue
    if (x.kind === 'var') {
      if (y.kind === 'var' && x.name === y.name) continue
      if (occursCheck && occursIn(x.name, y, store)) return false
      store.bind(x.name, y)
      continue
    }
    if (y.kind === 'var') {
      if (occursCheck && occursIn(y.name, x, store)) return false
      store.bind(y.name, x)
      continue
    }
    if (x.kind === 'atom') {
      if (y.kind !== 'atom' || x.name !== y.name) return false
      continue
    }
    if (x.kind === 'num') {
      if (y.kind !== 'num' || x.value !== y.value || x.float !== y.float) {
        if (!(y.kind === 'num' && Number.isNaN(x.value) && Number.isNaN(y.value) && x.float === y.float)) return false
      }
      continue
    }
    if (y.kind !== 'compound' || x.functor !== y.functor || x.args.length !== y.args.length) return false
    for (let i = x.args.length - 1; i >= 0; i--) stack.push(x.args[i] as Term, y.args[i] as Term)
  }
  return true
}

/**
 * Unify two terms, extending a substitution (Robinson unification, iterative). Variables are bound to the other side
 * as found, so the result is triangular; {@link mgu} returns the resolved most general unifier.
 *
 * @param a - A term.
 * @param b - Another term.
 * @param s - The substitution to extend (default empty; it is not modified).
 * @param options - Whether to perform the occurs check.
 * @returns The extended substitution, or null when the terms do not unify.
 * @concept unification
 * @example
 * ```ts
 * import { applySubstitution, parseTerm, termToString, unify } from 'omai-engine/logic'
 * const s = unify(parseTerm('f(X, g(Y))'), parseTerm('f(a, g(X))'))
 * termToString(applySubstitution(parseTerm('Y'), s)) // => 'a'
 * unify(parseTerm('f(a)'), parseTerm('f(b)')) // => null
 * unify(parseTerm('X'), parseTerm('f(X)'), undefined, { occursCheck: true }) // => null
 * ```
 */
export function unify(
  a: Term,
  b: Term,
  s: Substitution = EMPTY_SUBSTITUTION,
  options: UnifyOptions = {},
): Substitution | null {
  const m = new Map(s)
  const store: BindingStore = { get: (n) => m.get(n), bind: (n, t) => m.set(n, t) }
  return unifyInto(store, a, b, options.occursCheck ?? false) ? m : null
}

/**
 * A mutable store of variable bindings with a trail, for search procedures that bind and undo many times (the
 * resolution engine): {@link Bindings.unify} binds, {@link Bindings.mark} and {@link Bindings.undo} restore. Undo
 * entries may also be functions, run when the trail is unwound past them.
 *
 * @example
 * ```ts
 * import { Bindings, parseTerm, termToString } from 'omai-engine/logic'
 * const b = new Bindings()
 * const m = b.mark()
 * b.unify(parseTerm('f(X)'), parseTerm('f(a)'))
 * const bound = termToString(b.resolve(parseTerm('X')))
 * b.undo(m)
 * [bound, termToString(b.resolve(parseTerm('X')))] // => ['a', 'X']
 * ```
 */
export class Bindings implements BindingStore {
  private readonly map = new Map<string, Term>()
  private readonly trail: (string | (() => void))[] = []
  // A number for each trail entry, new each time an entry is pushed: an entry still there under the same number has not
  // been popped since, and then nothing below it has been either.
  private readonly stamps: number[] = []
  private stamp = 0
  private readonly memo = new WeakMap<Compound, Resolved>()

  /** The binding of a variable, if any. */
  get(name: string): Term | undefined {
    return this.map.get(name)
  }

  /** Bind a variable (recorded on the trail). */
  bind(name: string, t: Term): void {
    this.map.set(name, t)
    this.trail.push(name)
    this.stamps[this.trail.length - 1] = ++this.stamp
  }

  /** Record an action to run when the trail is unwound past this point. */
  onUndo(f: () => void): void {
    this.trail.push(f)
    this.stamps[this.trail.length - 1] = ++this.stamp
  }

  /** The current trail height. */
  mark(): number {
    return this.trail.length
  }

  /** Unwind the trail to a mark, unbinding variables and running undo actions. */
  undo(mark: number): void {
    while (this.trail.length > mark) {
      const e = this.trail.pop()
      if (typeof e === 'string') this.map.delete(e)
      else if (e !== undefined) e()
    }
  }

  /** Unify two terms under the current bindings; on failure the partial bindings stay until the caller undoes. */
  unify(a: Term, b: Term, occursCheck = false): boolean {
    return unifyInto(this, a, b, occursCheck)
  }

  /** Dereference the top of a term. */
  deref(t: Term): Term {
    return walk(t, this)
  }

  /** Apply the bindings to a term fully. */
  resolve(t: Term): Term {
    return applySubstitution(t, this)
  }

  /**
   * Apply the bindings to a term fully, as {@link Bindings.resolve} does and with the same result, remembering the
   * ground terms it makes: a compound reached through a bound variable whose resolution has no variable (so nothing can
   * be bound inside it later) is kept, and found again as long as none of the bindings it used has been undone. A long
   * list that a run carries from goal to goal is then resolved once, not once for each goal.
   *
   * @param t - The term.
   * @returns The instantiated term, equal to the one {@link Bindings.resolve} gives.
   * @example
   * ```ts
   * import { Bindings, parseTerm, termToString } from 'omai-engine/logic'
   * const b = new Bindings()
   * b.unify(parseTerm('p(L)'), parseTerm('p([1,2|T])'))
   * b.unify(parseTerm('T'), parseTerm('[3]'))
   * termToString(b.resolveShared(parseTerm('len(L, K)'))) // => 'len([1,2,3],K)'
   * ```
   */
  resolveShared(t: Term): Term {
    const top = this.trail.length
    const stamp = top === 0 ? 0 : (this.stamps[top - 1] as number)
    const active = new Set<string>()
    const opened: string[] = []
    // Whether the term the last call of `go` returned has no variable.
    let ground = true
    const go = (x: Term): Term => {
      if (x.kind === 'atom' || x.kind === 'num') {
        ground = true
        return x
      }
      const base = opened.length
      let above: SharedFrame | null = null
      let result: Term = x
      let hopped = false
      let tailGround = false
      for (;;) {
        while (result.kind === 'var') {
          const b = this.map.get(result.name)
          if (b === undefined || active.has(result.name)) break
          active.add(result.name)
          opened.push(result.name)
          result = b
          hopped = true
        }
        if (result.kind !== 'compound' || result.args.length === 0) {
          tailGround = result.kind !== 'var'
          break
        }
        if (hopped) {
          const known = this.memo.get(result)
          if (known !== undefined && this.holds(known)) {
            result = known.result
            tailGround = true
            break
          }
        }
        const cell: Compound = result
        const args = cell.args
        const last = args.length - 1
        let out: Term[] | null = null
        let argsGround = true
        for (let i = 0; i < last; i++) {
          const a = args[i] as Term
          const r = go(a)
          if (!ground) argsGround = false
          if (out === null) {
            if (r === a) continue
            out = args.slice()
          }
          out[i] = r
        }
        above = { cell, out, ground: argsGround, hopped, above }
        result = args[last] as Term
        hopped = false
      }
      let allGround = tailGround
      for (let f = above; f !== null; f = f.above) {
        const c = f.cell
        const last = c.args.length - 1
        let out = f.out
        if (out === null) {
          if (result === c.args[last]) result = c
          else {
            out = c.args.slice()
            out[last] = result
            result = { kind: 'compound', functor: c.functor, args: out }
          }
        } else {
          out[last] = result
          result = { kind: 'compound', functor: c.functor, args: out }
        }
        allGround = allGround && f.ground
        // A ground compound that came out unchanged has no variable at all, and holds for ever.
        if (allGround && f.hopped)
          this.memo.set(c, result === c ? { result, top: 0, stamp: 0 } : { result, top, stamp })
      }
      while (opened.length > base) active.delete(opened.pop() as string)
      ground = allGround
      return result
    }
    return go(t)
  }

  // Whether a remembered resolution still holds: the entry on top of the trail then is still there, so none of the
  // bindings below it (the ones the resolution used) has been undone.
  private holds(r: Resolved): boolean {
    return r.top === 0 || (r.top <= this.trail.length && this.stamps[r.top - 1] === r.stamp)
  }

  /** Apply the bindings to a term, writing at most `budget` nodes (see {@link applySubstitutionBounded}). */
  resolveBounded(t: Term, budget: number): Term {
    return applySubstitutionBounded(t, this, budget)
  }

  /** The number of bound variables. */
  get size(): number {
    return this.map.size
  }
}

/**
 * The most general unifier of two terms, fully resolved (idempotent: no bound variable occurs in a binding), with
 * the occurs check on by default.
 *
 * @param a - A term.
 * @param b - Another term.
 * @param options - The occurs check (default true here).
 * @returns The unifier, or null.
 * @concept unification
 * @example
 * ```ts
 * import { mgu, parseTerm, substitutionToString } from 'omai-engine/logic'
 * substitutionToString(mgu(parseTerm('p(X, f(Y))'), parseTerm('p(g(Z), f(a))'))) // => '{X/g(Z), Y/a}'
 * ```
 */
export function mgu(a: Term, b: Term, options: UnifyOptions = {}): Substitution | null {
  const s = unify(a, b, EMPTY_SUBSTITUTION, { occursCheck: options.occursCheck ?? true })
  return s === null ? null : resolveSubstitution(s)
}

/** The paths {@link unifyAlgorithm} logs. */
export type UnifyPath = 'unify/equations' | 'unify/substitution' | 'unify/rule'

/** What unification logs per step: the equations left, the variables bound, and the rule applied (with the equation). */
export const unifyContract: Contract<unknown, UnifyPath> = defineContract({
  'unify/equations': scalar({ description: 'equations still to solve' }),
  'unify/substitution': scalar({ description: 'variables bound so far' }),
  'unify/rule': message({
    description: 'the rule applied: delete, decompose, eliminate, or the clash or occurs check that failed',
    payload: { rule: 'name', left: 'term', right: 'term' },
  }),
})

/**
 * The state of {@link unifyAlgorithm}: the equations still to solve (a stack, the next on top), the bindings made so far
 * (triangular, as {@link unify} returns them), and whether unification failed.
 */
export interface UnifyState {
  readonly equations: [Term, Term][]
  readonly bindings: Record<string, Term>
  readonly failed: boolean
  /** The rule applied at the last step. */
  readonly rule: 'start' | 'delete' | 'decompose' | 'eliminate' | 'clash' | 'occurs'
}

/** One record of the `unify/rule` channel. */
export type UnifyStep = { readonly rule: string; readonly left: string; readonly right: string }

/** What {@link unifyAlgorithm} writes. */
export interface UnifyChannels {
  readonly 'unify/equations': RealSteps
  readonly 'unify/substitution': CountSteps
  readonly 'unify/rule': Stepped<readonly UnifyStep[]>
}

/**
 * The channels of {@link unifyAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { unifyChannels } from 'omai-engine/logic'
 * Object.keys(unifyChannels) // => ['unify/equations', 'unify/substitution', 'unify/rule']
 * ```
 */
export const unifyChannels: ChannelTable<UnifyChannels> = {
  'unify/equations': stepChannels.real(unifyContract['unify/equations'].description),
  'unify/substitution': stepChannels.integer(unifyContract['unify/substitution'].description),
  'unify/rule': stepChannel(
    unifyContract['unify/rule'].description,
    valueTypes.record({ rule: valueTypes.text(), left: valueTypes.text(), right: valueTypes.text() }),
  ),
}

/**
 * Robinson unification as a stepped algorithm, one equation per step: pop an equation and apply the rule that fits it,
 * *delete* when the sides are identical, *eliminate* when one side is a variable (bind it, after the occurs check if
 * asked), *decompose* a pair of compounds with the same functor and arity into equations on their arguments, and fail on a
 * *clash* of different symbols (or an *occurs* failure). It logs the equations left, the variables bound and the rule
 * applied, and is done (`converged`) when no equation remains, `failed` on a clash. The state serialises; read the
 * substitution with {@link unifierOf}. The bindings equal those of {@link unify}.
 *
 * @param a - A term.
 * @param b - Another term.
 * @param options - Whether to perform the occurs check (default false, as in Prolog).
 * @returns The algorithm.
 * @concept unification
 * @index algorithm Robinson unification, one equation per step.
 * @example
 * ```ts
 * import { parseTerm, unifierOf, unifyAlgorithm } from 'omai-engine/logic'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(unifyAlgorithm(parseTerm('f(X, g(Y))'), parseTerm('f(a, g(X))')), { maxSteps: 20 })
 * [run.status, run.steps, unifierOf(run.state)?.size] // => ['converged', 4, 2]
 * ```
 */
export function unifyAlgorithm(a: Term, b: Term, options: UnifyOptions = {}): Algorithm<UnifyState, UnifyPath> {
  const occursCheck = options.occursCheck ?? false
  const storeOf = (bindings: Record<string, Term>): BindingStore => ({
    get: (n) => bindings[n],
    bind: (n, t) => {
      bindings[n] = t
    },
  })
  return {
    name: 'logic/unify',
    schema: contractSchema(unifyContract),
    config: { occursCheck },
    init: () => ({ equations: [[a, b]], bindings: {}, failed: false, rule: 'start' }),
    step: (s, ctx) => {
      const store = storeOf(s.bindings)
      const [left, right] = s.equations.pop() as [Term, Term]
      // The same order as `unifyInto`: the pair was pushed (a, b), popped b first.
      const y = walk(right, store)
      const x = walk(left, store)
      let rule: UnifyState['rule'] = 'delete'
      let failed = false
      if (x === y || (x.kind === 'var' && y.kind === 'var' && x.name === y.name)) rule = 'delete'
      else if (x.kind === 'var') {
        if (occursCheck && occursIn(x.name, y, store)) {
          rule = 'occurs'
          failed = true
        } else {
          store.bind(x.name, y)
          rule = 'eliminate'
        }
      } else if (y.kind === 'var') {
        if (occursCheck && occursIn(y.name, x, store)) {
          rule = 'occurs'
          failed = true
        } else {
          store.bind(y.name, x)
          rule = 'eliminate'
        }
      } else if (x.kind === 'atom') {
        if (y.kind !== 'atom' || x.name !== y.name) {
          rule = 'clash'
          failed = true
        }
      } else if (x.kind === 'num') {
        if (y.kind !== 'num' || x.value !== y.value || x.float !== y.float) {
          if (!(y.kind === 'num' && Number.isNaN(x.value) && Number.isNaN(y.value) && x.float === y.float)) {
            rule = 'clash'
            failed = true
          }
        }
      } else if (y.kind !== 'compound' || x.functor !== y.functor || x.args.length !== y.args.length) {
        rule = 'clash'
        failed = true
      } else {
        rule = 'decompose'
        for (let i = x.args.length - 1; i >= 0; i--) s.equations.push([x.args[i] as Term, y.args[i] as Term])
      }
      ctx.log('unify/equations', s.equations.length)
      ctx.log('unify/substitution', Object.keys(s.bindings).length)
      ctx.emit('unify/rule', { rule, left: termToString(x), right: termToString(y) })
      return { equations: s.equations, bindings: s.bindings, failed, rule }
    },
    done: (s) => (s.failed ? 'failed' : s.equations.length === 0 ? 'converged' : undefined),
    reason: (s) =>
      s.rule === 'occurs'
        ? 'a variable occurs in its own binding'
        : s.failed
          ? 'two terms cannot be made equal'
          : undefined,
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as UnifyState,
  }
}

/**
 * The substitution of a finished unification state: triangular like {@link unify}'s, or null when it failed.
 *
 * @param state - A state of {@link unifyAlgorithm}.
 * @returns The substitution, or null.
 * @concept unification
 * @example
 * ```ts
 * import { parseTerm, unifierOf, unifyAlgorithm } from 'omai-engine/logic'
 * import { runAlgorithm } from 'omai-engine/trace'
 * unifierOf(runAlgorithm(unifyAlgorithm(parseTerm('f(a)'), parseTerm('f(b)')), { maxSteps: 5 }).state) // => null
 * ```
 */
export function unifierOf(state: UnifyState): Substitution | null {
  return state.failed ? null : new Map(Object.entries(state.bindings))
}

/**
 * Resolve a triangular substitution: apply it to each of its own bindings and drop trivial `X/X` bindings.
 *
 * @param s - The substitution.
 * @returns An idempotent substitution with the same effect.
 * @example
 * ```ts
 * import { parseTerm, resolveSubstitution, substitutionToString } from 'omai-engine/logic'
 * substitutionToString(resolveSubstitution(new Map([['X', parseTerm('f(Y)')], ['Y', parseTerm('a')]]))) // => '{X/f(a), Y/a}'
 * ```
 */
export function resolveSubstitution(s: Substitution): Substitution {
  const out = new Map<string, Term>()
  for (const name of s.keys()) {
    const t = applySubstitution({ kind: 'var', name }, s)
    if (!(t.kind === 'var' && t.name === name)) out.set(name, t)
  }
  return out
}

/**
 * Compose substitutions: applying the result equals applying `first` and then `second` (`t(first∘second)`).
 *
 * @param first - Applied first.
 * @param second - Applied second.
 * @returns The composition.
 * @example
 * ```ts
 * import { applySubstitution, composeSubstitutions, parseTerm, termToString } from 'omai-engine/logic'
 * const c = composeSubstitutions(new Map([['X', parseTerm('f(Y)')]]), new Map([['Y', parseTerm('a')], ['X', parseTerm('b')]]))
 * termToString(applySubstitution(parseTerm('g(X, Y)'), c)) // => 'g(f(a),a)'
 * ```
 */
export function composeSubstitutions(first: Substitution, second: Substitution): Substitution {
  const out = new Map<string, Term>()
  for (const [k, v] of first) {
    const t = applySubstitution(v, second)
    if (!(t.kind === 'var' && t.name === k)) out.set(k, t)
  }
  for (const [k, v] of second) if (!first.has(k)) out.set(k, v)
  return out
}

/**
 * Write a substitution as `{X/t, ...}`, bindings sorted by variable name.
 *
 * @param s - The substitution (null writes as `fail`).
 * @returns The text.
 * @example
 * ```ts
 * import { parseTerm, substitutionToString } from 'omai-engine/logic'
 * substitutionToString(new Map([['Y', parseTerm('b')], ['X', parseTerm('a')]])) // => '{X/a, Y/b}'
 * substitutionToString(null) // => 'fail'
 * ```
 */
export function substitutionToString(s: Substitution | null): string {
  if (s === null) return 'fail'
  const parts = [...s.entries()]
    .sort((p, q) => (p[0] < q[0] ? -1 : p[0] > q[0] ? 1 : 0))
    .map(([k, v]) => `${k}/${termToString(v)}`)
  return `{${parts.join(', ')}}`
}

/**
 * Rename every variable of a term with a function of its name (renaming apart).
 *
 * @param t - The term.
 * @param rename - The new name of each variable.
 * @returns The renamed term.
 * @example
 * ```ts
 * import { parseTerm, renameTerm, termToString } from 'omai-engine/logic'
 * termToString(renameTerm(parseTerm('f(X, g(Y, X))'), (n) => `${n}_1`)) // => 'f(X_1,g(Y_1,X_1))'
 * ```
 */
export function renameTerm(t: Term, rename: (name: string) => string): Term {
  if (t.kind === 'var') return { kind: 'var', name: rename(t.name) }
  if (t.kind !== 'compound') return t
  return { kind: 'compound', functor: t.functor, args: t.args.map((a) => renameTerm(a, rename)) }
}

/**
 * Rename a clause's variables apart from all others: each distinct variable becomes `_<n>` for consecutive `n`
 * starting at `start` (the convention of the resolution engine's fresh variables).
 *
 * @param c - The clause.
 * @param start - The first fresh number.
 * @returns The renamed clause and the next free number.
 * @example
 * ```ts
 * import { clauseToString, parseClause, renameApart } from 'omai-engine/logic'
 * const r = renameApart(parseClause('p(X, Y) :- q(Y, X).'), 7)
 * [clauseToString(r.clause), r.next] // => ['p(_7,_8) :- q(_8,_7).', 9]
 * ```
 */
export function renameApart(c: Clause, start: number): { readonly clause: Clause; readonly next: number } {
  const names = new Map<string, string>()
  let next = start
  const rename = (n: string): string => {
    let r = names.get(n)
    if (r === undefined) {
      r = `_${next++}`
      names.set(n, r)
    }
    return r
  }
  const head = renameTerm(c.head, rename)
  const body = c.body.map((g) => renameTerm(g, rename))
  return { clause: { head, body }, next }
}

/**
 * One-way matching: a substitution of the pattern's variables that makes it identical to the term (the term's
 * variables are treated as constants).
 *
 * @param pattern - The general term.
 * @param t - The instance.
 * @param s - Bindings to extend (default empty).
 * @returns The matcher, or null.
 * @example
 * ```ts
 * import { matchTerm, parseTerm, substitutionToString } from 'omai-engine/logic'
 * substitutionToString(matchTerm(parseTerm('f(X, Y)'), parseTerm('f(a, Z)'))) // => '{X/a, Y/Z}'
 * matchTerm(parseTerm('f(a)'), parseTerm('f(X)')) // => null
 * ```
 */
export function matchTerm(pattern: Term, t: Term, s: Substitution = EMPTY_SUBSTITUTION): Substitution | null {
  const m = new Map(s)
  const stack: [Term, Term][] = [[pattern, t]]
  for (let pair = stack.pop(); pair !== undefined; pair = stack.pop()) {
    const [p, x] = pair
    if (p.kind === 'var') {
      const b = m.get(p.name)
      if (b === undefined) m.set(p.name, x)
      else if (!identical(b, x)) return null
      continue
    }
    if (p.kind === 'atom') {
      if (x.kind !== 'atom' || x.name !== p.name) return null
      continue
    }
    if (p.kind === 'num') {
      if (x.kind !== 'num' || x.value !== p.value || x.float !== p.float) return null
      continue
    }
    if (x.kind !== 'compound' || x.functor !== p.functor || x.args.length !== p.args.length) return null
    for (let i = 0; i < p.args.length; i++) stack.push([p.args[i] as Term, x.args[i] as Term])
  }
  return m
}

function identical(a: Term, b: Term): boolean {
  if (a.kind !== b.kind) return false
  if (a.kind === 'var') return a.name === (b as Var).name
  if (a.kind === 'atom') return a.name === (b as typeof a).name
  if (a.kind === 'num') return a.value === (b as typeof a).value && a.float === (b as typeof a).float
  const y = b as Compound
  return (
    a.functor === y.functor &&
    a.args.length === y.args.length &&
    a.args.every((x, i) => identical(x, y.args[i] as Term))
  )
}

/**
 * Whether two terms are variants: equal up to a consistent one-to-one renaming of variables.
 *
 * @param a - A term.
 * @param b - Another term.
 * @returns True for variants.
 * @example
 * ```ts
 * import { isVariant, parseTerm } from 'omai-engine/logic'
 * [isVariant(parseTerm('f(X,Y,X)'), parseTerm('f(A,B,A)')), isVariant(parseTerm('f(X,Y)'), parseTerm('f(A,A)'))] // => [true, false]
 * ```
 */
export function isVariant(a: Term, b: Term): boolean {
  const ab = matchTerm(a, b)
  if (ab === null) return false
  const images = new Set<string>()
  for (const v of ab.values()) {
    if (v.kind !== 'var' || images.has(v.name)) return false
    images.add(v.name)
  }
  return true
}

// ------------------------------------------------------------------------------------------------ Martelli-Montanari

/** An equation `left = right` of a unification problem. */
export interface Equation {
  readonly left: Term
  readonly right: Term
}

/** The Martelli-Montanari rule applied in a step. */
export type MMRule = 'delete' | 'decompose' | 'conflict' | 'swap' | 'eliminate' | 'check' | 'solved'

/** One step of the Martelli-Montanari algorithm: the rule, the equation it acted on, and the equations after it. */
export interface MMStep {
  readonly rule: MMRule
  readonly equation: Equation | null
  readonly equations: readonly Equation[]
}

/** The state of a traced Martelli-Montanari run. */
export interface MMState {
  /** Unsolved equations. */
  readonly pending: readonly Equation[]
  /** Solved equations `X = t`, each variable occurring nowhere else. */
  readonly solved: readonly Equation[]
  readonly status: 'running' | 'unified' | 'clash' | 'occurs'
  readonly last: MMStep | null
}

/** One record of the `rule` channel. */
export type RuleApplied = {
  readonly event: string
  readonly rule: string
  readonly equation: string
  readonly occurs?: boolean
}

/** One record of the `equation` channel. */
export type AddedEquation = { readonly event: string; readonly equation: string }

/** One record of the `substitute` channel. */
export type RewrittenEquation = {
  readonly event: string
  readonly variable: string
  readonly term: string
  readonly before: string
  readonly after: string
}

/** What {@link unificationAlgorithm} writes. */
export interface UnificationChannels {
  readonly pending: RealSteps
  readonly solved: RealSteps
  readonly rule: Stepped<readonly RuleApplied[]>
  readonly equation: Stepped<readonly AddedEquation[]>
  readonly substitute: Stepped<readonly RewrittenEquation[]>
}

/**
 * The channels of {@link unificationAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { unificationChannels } from 'omai-engine/logic'
 * Object.keys(unificationChannels) // => ['pending', 'solved', 'rule', 'equation', 'substitute']
 * ```
 */
export const unificationChannels: ChannelTable<UnificationChannels> = {
  pending: stepChannels.real('equations still to process'),
  solved: stepChannels.real('equations in solved form'),
  rule: stepChannel(
    'the rule applied in the step, first of its sub-step events',
    valueTypes.record({
      event: valueTypes.text(),
      rule: valueTypes.text(),
      equation: valueTypes.text(),
      occurs: valueTypes.optional(valueTypes.flag()),
    }),
  ),
  equation: stepChannel(
    'an equation a decomposition adds',
    valueTypes.record({ event: valueTypes.text(), equation: valueTypes.text() }),
  ),
  substitute: stepChannel(
    'an equation an elimination rewrites',
    valueTypes.record({
      event: valueTypes.text(),
      variable: valueTypes.text(),
      term: valueTypes.text(),
      before: valueTypes.text(),
      after: valueTypes.text(),
    }),
  ),
}

const MM_SCHEMA: TraceSchema = channels({
  metrics: {
    pending: { description: unificationChannels.pending.description },
    solved: { description: unificationChannels.solved.description },
  },
  messages: {
    rule: {
      description: unificationChannels.rule.description,
      payload: {
        rule: 'delete, decompose, conflict, swap, eliminate or check',
        equation: 'the equation',
        occurs: 'true for an elimination whose variable occurs in its term (occurs check off)',
      },
    },
    equation: { description: unificationChannels.equation.description, payload: { equation: 'the equation' } },
    substitute: {
      description: unificationChannels.substitute.description,
      payload: { variable: 'the variable', term: 'its term', before: 'the equation before', after: 'and after' },
    },
  },
})

/**
 * The sub-step events of a Martelli-Montanari step, in the order they are emitted: the rule applied, then the
 * equations a decomposition adds or the equations an elimination rewrites. Read them with `subSteps` of
 * `omai-engine/trace` (path `rule`, `equation` or `substitute`).
 */
export type UnificationEvent =
  | { readonly event: 'rule'; readonly rule: MMRule; readonly equation: string; readonly occurs?: boolean }
  | { readonly event: 'equation'; readonly equation: string }
  | {
      readonly event: 'substitute'
      readonly variable: string
      readonly term: string
      readonly before: string
      readonly after: string
    }

/** Options of {@link unificationAlgorithm} and {@link martelliMontanari}. */
export interface MMOptions {
  /**
   * Fail on X = t when X occurs in t (default true, the algorithm as published); false makes it an elimination that
   * binds X to a term containing it, as Prolog's `=/2` does (`f(X, g(X)) = f(Y, Y)` binds Y to g(Y)).
   */
  readonly occursCheck?: boolean
}

function substituteEq(e: Equation, name: string, t: Term): Equation {
  const s = new Map([[name, t]])
  return { left: applySubstitution(e.left, s), right: applySubstitution(e.right, s) }
}

const showEquation = (e: Equation): string => `${termToString(e.left)} = ${termToString(e.right)}`

function mmStep(state: MMState, occursCheck: boolean, emit: (event: UnificationEvent) => void): MMState {
  const [e, ...rest] = state.pending
  if (e === undefined) return { ...state, status: 'unified', last: { rule: 'solved', equation: null, equations: [] } }
  const { left: l, right: r } = e
  const done = (
    rule: MMRule,
    pending: Equation[],
    solved: readonly Equation[],
    status: MMState['status'],
    occurs = false,
  ): MMState => {
    emit({ event: 'rule', rule, equation: showEquation(e), ...(occurs ? { occurs } : {}) })
    return { pending, solved, status, last: { rule, equation: e, equations: [...pending, ...solved] } }
  }
  if (l.kind === 'var' && r.kind === 'var' && l.name === r.name) return done('delete', rest, state.solved, 'running')
  if (l.kind !== 'var' && r.kind === 'var')
    return done('swap', [{ left: r, right: l }, ...rest], state.solved, 'running')
  if (l.kind === 'var') {
    const occurs = occursIn(l.name, r)
    if (occurs && occursCheck) return done('check', rest, state.solved, 'occurs')
    const rewrite = (x: Equation): Equation => substituteEq(x, l.name, r)
    const pending = rest.map(rewrite)
    const solved = [...state.solved.map(rewrite), e]
    const next = done('eliminate', pending, solved, 'running', occurs)
    const before = [...rest, ...state.solved]
    const after = [...pending, ...solved]
    for (const [i, x] of before.entries()) {
      const y = after[i] as Equation
      if (y.left !== x.left || y.right !== x.right) {
        emit({
          event: 'substitute',
          variable: l.name,
          term: termToString(r),
          before: showEquation(x),
          after: showEquation(y),
        })
      }
    }
    return next
  }
  if (l.kind === 'compound' && r.kind === 'compound') {
    if (l.functor !== r.functor || l.args.length !== r.args.length) return done('conflict', rest, state.solved, 'clash')
    const args = l.args.map((a, i) => ({ left: a, right: r.args[i] as Term }))
    const next = done('decompose', [...args, ...rest], state.solved, 'running')
    for (const a of args) emit({ event: 'equation', equation: showEquation(a) })
    return next
  }
  const same =
    (l.kind === 'atom' && r.kind === 'atom' && l.name === r.name) ||
    (l.kind === 'num' && r.kind === 'num' && l.value === r.value && l.float === r.float)
  return same ? done('delete', rest, state.solved, 'running') : done('conflict', rest, state.solved, 'clash')
}

/**
 * The Martelli-Montanari unification algorithm as a traced {@link Algorithm}: each step applies one rule (delete,
 * decompose, conflict, swap, eliminate, occurs check) to the first pending equation, so a figure can animate how a
 * set of equations reaches solved form. Each step emits its sub-step events (`UnificationEvent`: the rule, then the
 * equations a decomposition adds or those an elimination rewrites), read back with `subSteps` of
 * `omai-engine/trace` from a run recorded with messages. With the occurs check (the default) `X = f(X)` fails with
 * `occurs`; without it, it is eliminated as Prolog's `=/2` would bind it.
 *
 * @param equations - The equations to solve.
 * @param options - The occurs check (default true).
 * @returns The algorithm.
 * @concept unification
 * @index algorithm Martelli-Montanari unification.
 * @example
 * ```ts
 * import { parseTerm, unificationAlgorithm } from 'omai-engine/logic'
 * import { recorder, runAlgorithm, subSteps, tracePolicy } from 'omai-engine/trace'
 * const rec = recorder()
 * const equations = [{ left: parseTerm('f(X, b)'), right: parseTerm('f(a, Y)') }]
 * runAlgorithm(unificationAlgorithm(equations), { maxSteps: 10, tracer: rec, policy: tracePolicy({ messages: true }) })
 * subSteps(rec.run(), { step: 0 }).map((e) => e.kind) // => ['rule', 'equation', 'equation']
 * ```
 */
export function unificationAlgorithm(
  equations: readonly Equation[],
  options: MMOptions = {},
): Algorithm<MMState, keyof UnificationChannels> {
  const occursCheck = options.occursCheck ?? true
  return {
    name: 'martelli-montanari',
    config: { equations: equations.length, occursCheck },
    schema: MM_SCHEMA,
    init: () => ({ pending: [...equations], solved: [], status: 'running', last: null }),
    step: (s, ctx) => mmStep(s, occursCheck, (event) => ctx.emit(event.event, event)),
    done: (s) => (s.status === 'unified' ? 'converged' : s.status === 'running' ? undefined : 'stopped'),
    reason: (s) =>
      s.status === 'clash' ? 'two symbols clash' : s.status === 'occurs' ? 'the occurs check failed' : undefined,
    observe: (s): ObservationOf<UnificationChannels> => ({
      metrics: { pending: s.pending.length, solved: s.solved.length },
    }),
  }
}

/** The outcome of {@link martelliMontanari}. */
export interface MMResult {
  /** The most general unifier (solved form), or null on a clash or occurs-check failure. */
  readonly unifier: Substitution | null
  readonly status: 'unified' | 'clash' | 'occurs' | 'budget'
  /** Every rule application in order. */
  readonly steps: readonly MMStep[]
}

/**
 * Solve unification equations by the Martelli-Montanari rules, recording each step.
 *
 * @param a - A term, or a list of equations.
 * @param b - The other term (when `a` is a term).
 * @param options - A step budget (default 10000) and the occurs check (default true).
 * @returns The unifier, the status and the steps.
 * @throws OmaiError with code `value` when a term is given without its partner.
 * @concept unification
 * @example
 * ```ts
 * import { martelliMontanari, parseTerm, substitutionToString } from 'omai-engine/logic'
 * const r = martelliMontanari(parseTerm('f(X, g(X))'), parseTerm('f(a, Y)'))
 * substitutionToString(r.unifier) // => '{X/a, Y/g(a)}'
 * r.steps.map((s) => s.rule) // => ['decompose', 'eliminate', 'swap', 'eliminate', 'solved']
 * martelliMontanari(parseTerm('X'), parseTerm('f(X)')).status // => 'occurs'
 * substitutionToString(martelliMontanari(parseTerm('f(X, g(X))'), parseTerm('f(Y, Y)'), { occursCheck: false }).unifier) // => '{X/g(Y), Y/g(Y)}'
 * ```
 */
export function martelliMontanari(
  a: Term | readonly Equation[],
  b?: Term,
  options: { readonly maxSteps?: number } & MMOptions = {},
): MMResult {
  let equations: readonly Equation[]
  if (Array.isArray(a)) equations = a as readonly Equation[]
  else {
    if (b === undefined) throw new OmaiError('value', 'martelliMontanari: two terms or a list of equations')
    equations = [{ left: a as Term, right: b }]
  }
  const steps: MMStep[] = []
  const algorithm = unificationAlgorithm(
    equations,
    options.occursCheck === undefined ? {} : { occursCheck: options.occursCheck },
  )
  const recording: Algorithm<MMState> = {
    ...algorithm,
    step: (s, ctx) => {
      const n = algorithm.step(s, ctx)
      if (n.last !== null) steps.push(n.last)
      return n
    },
  }
  const { state } = runAlgorithm(recording, { maxSteps: options.maxSteps ?? 10_000 })
  const status = state.status === 'running' ? 'budget' : state.status
  const unifier =
    status === 'unified' ? new Map(state.solved.map((e) => [(e.left as Var).name, e.right] as [string, Term])) : null
  return { unifier, status, steps }
}

/**
 * The variables bound by a substitution that also occur in a term (to restrict an answer to a query's variables).
 *
 * @param s - The substitution.
 * @param t - The term whose variables to keep.
 * @returns The restricted, resolved substitution.
 * @example
 * ```ts
 * import { parseTerm, restrictSubstitution, substitutionToString } from 'omai-engine/logic'
 * substitutionToString(restrictSubstitution(new Map([['X', parseTerm('f(Y)')], ['Y', parseTerm('b')]]), parseTerm('p(X)'))) // => '{X/f(b)}'
 * ```
 */
export function restrictSubstitution(s: Substitution, t: Term): Substitution {
  const out = new Map<string, Term>()
  for (const v of termVariables(t)) {
    const r = applySubstitution(v, s)
    if (!(r.kind === 'var' && r.name === v.name)) out.set(v.name, r)
  }
  return out
}
