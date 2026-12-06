/**
 * Knowledge compilation for weighted model counting: a propositional formula compiled to a decision diagram (a reduced
 * ordered binary decision diagram, which is a deterministic decomposable negation normal form: every node is
 * `(not x and low) or (x and high)`), on which the probability that independent Bernoulli variables satisfy the formula
 * is one upward pass, and its gradient in every probability one upward and one downward pass (Darwiche and Marquis 2002;
 * Darwiche 2003). The count is also evaluated on tensors, elementwise over broadcast shapes and differentiable by the
 * library's autodiff, and in log space for the semantic loss of Xu et al. (2018), the negative log of the probability
 * that a network's Boolean outputs satisfy a logical constraint. ProbLog inference compiles its proofs to the same
 * circuits (`problog.ts`).
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  clip,
  log,
  log1p,
  mul,
  neg,
  promoteFloat,
  softplus,
  sub,
  type TensorLike,
  tensor,
  type Value,
} from '../tensor/index.ts'
import { type Formula, parseFormula } from './propositional.ts'

/** The probability of each variable being true: plain numbers, or tensors of one broadcast shape. */
export type Probabilities = Readonly<Record<string, number | TensorLike>>

/** A compiled formula: a decision diagram evaluated as a weighted model count. */
export interface Circuit {
  /** The variables of the formula that the diagram tests, in the diagram's order (top first). */
  readonly variables: readonly string[]
  /** The number of decision nodes. */
  readonly size: number
  /**
   * The probability that independent Bernoulli variables with these probabilities satisfy the formula (the weighted
   * model count with weights `p` and `1 - p`), by one upward pass. Plain numbers give a number; tensors give a tensor,
   * elementwise over their broadcast shape and differentiable in them.
   */
  evaluate(probabilities: Readonly<Record<string, number>>): number
  evaluate(probabilities: Probabilities): Value
  /** The negative log of {@link Circuit.evaluate} on tensors, computed in log space (probabilities clipped to [1e-15, 1 - 1e-15]); +infinity for an unsatisfiable formula. */
  negLogEvaluate(probabilities: Probabilities): Value
  /** The probability and its derivative with respect to each variable's probability (0 for a variable the diagram does not test), by one upward and one downward pass, in plain numbers. */
  gradient(probabilities: Readonly<Record<string, number>>): {
    readonly value: number
    readonly gradient: Readonly<Record<string, number>>
  }
}

/** Options of {@link compileDdnnf}. */
export interface CompileOptions {
  /** The order in which the diagram tests the variables (default: first occurrence in the formula). Any variable not listed follows. */
  readonly order?: readonly string[]
}

interface Diagram {
  /** The variable index of each node (terminals have -1). */
  readonly variable: number[]
  readonly low: number[]
  readonly high: number[]
  readonly names: string[]
}

const FALSE = 0
const TRUE = 1

function firstOccurrence(f: Formula, into: Set<string>): void {
  switch (f.kind) {
    case 'var':
      into.add(f.name)
      return
    case 'const':
      return
    case 'not':
      firstOccurrence(f.arg, into)
      return
    case 'and':
    case 'or':
      for (const a of f.args) firstOccurrence(a, into)
      return
    default:
      firstOccurrence(f.left, into)
      firstOccurrence(f.right, into)
  }
}

/** Build the reduced ordered diagram of a formula by memoised apply. */
function build(f: Formula, order: readonly string[]): { diagram: Diagram; root: number } {
  const rank = new Map(order.map((v, i) => [v, i]))
  const variable: number[] = [-1, -1]
  const low: number[] = [-1, -1]
  const high: number[] = [-1, -1]
  const unique = new Map<string, number>()
  const make = (v: number, lo: number, hi: number): number => {
    if (lo === hi) return lo
    const key = `${v},${lo},${hi}`
    const hit = unique.get(key)
    if (hit !== undefined) return hit
    variable.push(v)
    low.push(lo)
    high.push(hi)
    unique.set(key, variable.length - 1)
    return variable.length - 1
  }
  const level = (n: number): number => (n < 2 ? Number.POSITIVE_INFINITY : (variable[n] as number))
  const memo = new Map<string, number>()
  const apply = (op: 'and' | 'or' | 'xor', a: number, b: number): number => {
    if (op === 'and') {
      if (a === FALSE || b === FALSE) return FALSE
      if (a === TRUE) return b
      if (b === TRUE) return a
      if (a === b) return a
    } else if (op === 'or') {
      if (a === TRUE || b === TRUE) return TRUE
      if (a === FALSE) return b
      if (b === FALSE) return a
      if (a === b) return a
    } else {
      if (a === b) return FALSE
      if (a === FALSE) return b
      if (b === FALSE) return a
    }
    const [x, y] = a < b ? [a, b] : [b, a]
    const key = `${op},${x},${y}`
    const hit = memo.get(key)
    if (hit !== undefined) return hit
    const v = Math.min(level(a), level(b))
    const [a0, a1] = level(a) === v ? [low[a] as number, high[a] as number] : [a, a]
    const [b0, b1] = level(b) === v ? [low[b] as number, high[b] as number] : [b, b]
    const r = make(v, apply(op, a0, b0), apply(op, a1, b1))
    memo.set(key, r)
    return r
  }
  const negateMemo = new Map<number, number>()
  const negate = (a: number): number => {
    if (a === FALSE) return TRUE
    if (a === TRUE) return FALSE
    const hit = negateMemo.get(a)
    if (hit !== undefined) return hit
    const r = make(variable[a] as number, negate(low[a] as number), negate(high[a] as number))
    negateMemo.set(a, r)
    return r
  }
  const go = (g: Formula): number => {
    switch (g.kind) {
      case 'var': {
        const r = rank.get(g.name)
        if (r === undefined) throw new OmaiError('value', `compileDdnnf: variable '${g.name}' is not in the order`)
        return make(r, FALSE, TRUE)
      }
      case 'const':
        return g.value ? TRUE : FALSE
      case 'not':
        return negate(go(g.arg))
      case 'and':
        return g.args.reduce((acc, x) => apply('and', acc, go(x)), TRUE)
      case 'or':
        return g.args.reduce((acc, x) => apply('or', acc, go(x)), FALSE)
      case 'implies':
        return apply('or', negate(go(g.left)), go(g.right))
      case 'iff':
        return negate(apply('xor', go(g.left), go(g.right)))
      case 'xor':
        return apply('xor', go(g.left), go(g.right))
    }
  }
  const root = go(f)
  return { diagram: { variable, low, high, names: [...order] }, root }
}

const isNumber = (x: unknown): x is number => typeof x === 'number'

/** x * p where either may be a plain number (a terminal's value) or a tensor. */
const scale = (p: number | Value, x: number | Value): number | Value => {
  if (isNumber(x)) {
    if (x === 0) return 0
    if (x === 1) return p
    return isNumber(p) ? p * x : mul(p, x)
  }
  return mul(p, x)
}

const plus = (a: number | Value, b: number | Value): number | Value => (isNumber(a) && isNumber(b) ? a + b : add(a, b))

/**
 * Compile a propositional formula to a decision diagram for weighted model counting. The diagram is a decision-DNNF:
 * deterministic (the two branches of a node are exclusive) and decomposable (they share no tested variable below), so the
 * probability of the formula under independent Bernoulli variables is one sum of products per node, and its gradient one
 * downward pass more. The size depends on the variable order; the default follows the formula's first occurrences.
 *
 * @param formula - A formula, or text parsed by `parseFormula`.
 * @param options - The variable order.
 * @returns The circuit.
 * @throws OmaiError with code `value` for text that does not parse.
 * @concept knowledge-compilation
 * @index function Compile a formula to a decision-DNNF circuit with evaluate and gradient passes.
 * @example
 * ```ts
 * import { compileDdnnf } from 'omai-engine/logic'
 * // The exactly-one constraint over three Bernoulli outputs: p1 (1 - p2) (1 - p3) + ... = 0.375 at one half each.
 * const c = compileDdnnf('(x1 | x2 | x3) & (~x1 | ~x2) & (~x1 | ~x3) & (~x2 | ~x3)')
 * c.evaluate({ x1: 0.5, x2: 0.5, x3: 0.5 }) // => 0.375
 * c.gradient({ x1: 0.5, x2: 0.5, x3: 0.5 }).gradient['x1'] // => -0.25
 * ```
 */
export function compileDdnnf(formula: Formula | string, options: CompileOptions = {}): Circuit {
  const f = typeof formula === 'string' ? parseFormula(formula) : formula
  const seen = new Set<string>(options.order ?? [])
  firstOccurrence(f, seen)
  const { diagram, root } = build(f, [...seen])
  const { variable, low, high, names } = diagram
  // The nodes reachable from the root, children before parents (a child always has the smaller id).
  const reachable: number[] = []
  const mark = new Set<number>()
  const visit = (n: number): void => {
    if (n < 2 || mark.has(n)) return
    mark.add(n)
    visit(low[n] as number)
    visit(high[n] as number)
  }
  visit(root)
  for (const n of [...mark].sort((a, b) => a - b)) reachable.push(n)
  const tested = [...new Set(reachable.map((n) => variable[n] as number))]
    .sort((a, b) => a - b)
    .map((i) => names[i] as string)
  const need = (probabilities: Probabilities, name: string): number | TensorLike => {
    const p = probabilities[name]
    if (p === undefined) throw new OmaiError('value', `circuit: no probability for variable '${name}'`)
    return p
  }

  function evaluate(probabilities: Readonly<Record<string, number>>): number
  function evaluate(probabilities: Probabilities): Value
  function evaluate(probabilities: Probabilities): number | Value {
    const allNumbers = tested.every((t) => isNumber(need(probabilities, t)))
    const value = new Map<number, number | Value>([
      [FALSE, 0],
      [TRUE, 1],
    ])
    const weights = new Map<number, [number | Value, number | Value]>()
    for (const t of tested) {
      const p = need(probabilities, t)
      const pv: number | Value = isNumber(p) ? p : (promoteFloat(p)[0] as Value)
      weights.set(names.indexOf(t), [pv, isNumber(pv) ? 1 - pv : sub(1, pv)])
    }
    for (const n of reachable) {
      const [p, q] = weights.get(variable[n] as number) as [number | Value, number | Value]
      value.set(
        n,
        plus(
          scale(p, value.get(high[n] as number) as number | Value),
          scale(q, value.get(low[n] as number) as number | Value),
        ),
      )
    }
    const r = value.get(root) as number | Value
    return allNumbers ? (r as number) : isNumber(r) ? tensor(r) : r
  }

  const negLogEvaluate = (probabilities: Probabilities): Value => {
    // Log of the value of each node; null stands for log 0 = -infinity, the number 0 for log 1.
    const logValue = new Map<number, number | Value | null>([
      [FALSE, null],
      [TRUE, 0],
    ])
    const weights = new Map<number, [Value, Value]>()
    for (const t of tested) {
      const p = clip(promoteFloat(need(probabilities, t))[0] as Value, 1e-15, 1 - 1e-15)
      weights.set(names.indexOf(t), [log(p), log1p(neg(p))])
    }
    const shift = (w: Value, x: number | Value | null): number | Value | null =>
      x === null ? null : isNumber(x) ? (x === 0 ? w : add(w, x)) : add(w, x)
    for (const n of reachable) {
      const [lp, lq] = weights.get(variable[n] as number) as [Value, Value]
      const a = shift(lp, logValue.get(high[n] as number) ?? null)
      const b = shift(lq, logValue.get(low[n] as number) ?? null)
      if (a === null || b === null) logValue.set(n, a ?? b)
      else logValue.set(n, add(a, softplus(sub(b, a))))
    }
    const r = logValue.get(root)
    if (r === null || r === undefined) return tensor(Number.POSITIVE_INFINITY)
    return neg(isNumber(r) ? tensor(r) : r)
  }

  const gradient = (
    probabilities: Readonly<Record<string, number>>,
  ): { readonly value: number; readonly gradient: Readonly<Record<string, number>> } => {
    const value = new Map<number, number>([
      [FALSE, 0],
      [TRUE, 1],
    ])
    const p = (n: number): number => need(probabilities, names[variable[n] as number] as string) as number
    for (const n of reachable) {
      value.set(
        n,
        p(n) * (value.get(high[n] as number) as number) + (1 - p(n)) * (value.get(low[n] as number) as number),
      )
    }
    // The downward pass: the adjoint of a node is the derivative of the root with respect to its value.
    const adjoint = new Map<number, number>([[root, 1]])
    const derivative: Record<string, number> = Object.fromEntries(names.map((t) => [t, 0]))
    for (const n of [...reachable].reverse()) {
      const a = adjoint.get(n) ?? 0
      const hi = high[n] as number
      const lo = low[n] as number
      adjoint.set(hi, (adjoint.get(hi) ?? 0) + a * p(n))
      adjoint.set(lo, (adjoint.get(lo) ?? 0) + a * (1 - p(n)))
      const name = names[variable[n] as number] as string
      derivative[name] = (derivative[name] ?? 0) + a * ((value.get(hi) as number) - (value.get(lo) as number))
    }
    return { value: value.get(root) as number, gradient: derivative }
  }

  return { variables: tested, size: reachable.length, evaluate, negLogEvaluate, gradient }
}

/**
 * The probability that independent Bernoulli variables satisfy a propositional formula, the weighted model count with
 * weights `p` and `1 - p`: elementwise over broadcast tensors and differentiable in the probabilities. It compiles the
 * formula with {@link compileDdnnf} (compile once and call `evaluate` in a loop when the formula does not change).
 *
 * @param formula - A formula, or text parsed by `parseFormula`.
 * @param probabilities - The probability of each variable of the formula, as a number or a tensor.
 * @returns The probability, a tensor of the broadcast shape.
 * @throws OmaiError with code `value` for a variable without a probability.
 * @concept knowledge-compilation
 * @index function Probability that Bernoulli variables satisfy a formula, differentiable weighted model count.
 * @example
 * ```ts
 * import { weightedModelCount } from 'omai-engine/logic'
 * import { toArray } from 'omai-engine/tensor'
 * // x | y with p(x) = 0.5 and p(y) over a batch: 0.5 + 0.5 p(y).
 * toArray(weightedModelCount('x | y', { x: 0.5, y: [0, 0.5, 1] })) // => [0.5, 0.75, 1]
 * ```
 */
export function weightedModelCount(formula: Formula | string, probabilities: Probabilities): Value {
  const count = compileDdnnf(formula).evaluate(probabilities)
  return isNumber(count) ? tensor(count) : count
}

/**
 * The semantic loss of a logical constraint (Xu et al. 2018): the negative log of the probability that independent
 * Bernoulli outputs with these probabilities satisfy it, `-log weightedModelCount`, computed in log space so that a
 * small count does not underflow. It is zero exactly when the outputs satisfy the constraint with certainty, and
 * differentiable in the probabilities (clipped to [1e-15, 1 - 1e-15]), so it trains a network towards outputs that obey
 * the constraint without labels.
 *
 * @param formula - The constraint, a formula or text.
 * @param probabilities - The probability of each variable, a number or a tensor.
 * @returns The loss, a tensor of the broadcast shape.
 * @throws OmaiError with code `value` for a variable without a probability.
 * @concept knowledge-compilation
 * @index function Semantic loss, the negative log probability that outputs satisfy a constraint.
 * @example
 * ```ts
 * import { semanticLoss } from 'omai-engine/logic'
 * import { toArray } from 'omai-engine/tensor'
 * // Exactly one of two outputs: the count is 2 p (1 - p), so the loss at one half is -log 0.5.
 * Math.abs((toArray(semanticLoss('(a | b) & ~(a & b)', { a: 0.5, b: 0.5 })) as number) - Math.LN2) < 1e-12 // => true
 * ```
 */
export function semanticLoss(formula: Formula | string, probabilities: Probabilities): Value {
  return compileDdnnf(formula).negLogEvaluate(probabilities)
}
