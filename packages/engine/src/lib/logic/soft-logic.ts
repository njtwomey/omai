/**
 * Probabilistic soft logic on hinge-loss Markov random fields: weighted first-order rules over truth values in [0, 1]
 * (`friends(A, B) & votes(A, P) -> votes(B, P)`, Lukasiewicz logic) grounded against a set of constants and observed
 * truth values into the hinge potentials of `hinge-mrf.ts` (a rule's distance to satisfaction is
 * `max(0, sum of body literals - (k - 1) - sum of head literals)`), and weight learning by the perceptron-style
 * approximation of the likelihood gradient: the difference between the rule's total distance to satisfaction at the
 * observed truth values and at the MAP state.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { type HingeMrfOptions, type HingePotential, hingeMrfMap } from './hinge-mrf.ts'
import { parseTerm } from './parse.ts'
import { atom, type Term, termToString, termVariables } from './terms.ts'
import { applySubstitution } from './unify.ts'

/** A weighted rule of probabilistic soft logic. */
export interface SoftRule {
  /** The weight (non-negative). */
  readonly weight: number
  /**
   * The rule as text: body literals joined by `&`, then `->`, then head literals joined by `|`; a literal is an atom
   * `pred(A, b)` (an uppercase first letter is a variable, anything else a constant) with an optional `~` or `!` in
   * front. A rule without a body is `-> head`; a prior on an atom is `-> ~votes(B, P)`.
   */
  readonly rule: string
  /** Square the distance to satisfaction (default false: linear). */
  readonly squared?: boolean
}

/** A ground potential and the rule it came from. */
export interface GroundPotential extends HingePotential {
  /** The index of the rule. */
  readonly rule: number
}

/** The grounding of a set of rules. */
export interface SoftLogicGrounding {
  /** The unknown ground atoms, in the order of the truth vector. */
  readonly atoms: readonly string[]
  readonly atomIndex: ReadonlyMap<string, number>
  readonly potentials: readonly GroundPotential[]
}

/** Options of {@link groundSoftLogic}. */
export interface SoftGroundingOptions {
  /** Predicates whose atoms are all observed: an atom without evidence is false (closed world). The others are unknown unless observed. */
  readonly closed?: readonly string[]
  /** Keep potentials that no truth value can change (all atoms observed) and that are violated (default false). */
  readonly keepConstant?: boolean
}

interface Literal {
  readonly term: Term
  readonly negated: boolean
}

interface ParsedRule {
  readonly body: readonly Literal[]
  readonly head: readonly Literal[]
}

/** Split a text on a separator outside parentheses. */
function splitTop(text: string, separator: string): string[] {
  const parts: string[] = []
  let depth = 0
  let start = 0
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (c === '(') depth++
    else if (c === ')') depth--
    else if (depth === 0 && text.startsWith(separator, i)) {
      parts.push(text.slice(start, i))
      start = i + separator.length
      i += separator.length - 1
    }
  }
  parts.push(text.slice(start))
  return parts
}

function parseRule(text: string): ParsedRule {
  const sides = splitTop(text, '->')
  if (sides.length !== 2) throw new OmaiError('value', `soft rule '${text}' needs exactly one '->'`)
  const literals = (side: string, separator: string): Literal[] =>
    side.trim() === ''
      ? []
      : splitTop(side, separator).map((raw) => {
          const t = raw.trim()
          const negated = t.startsWith('~') || t.startsWith('!')
          return { term: parseTerm(negated ? t.slice(1).trim() : t), negated }
        })
  const head = literals(sides[1] as string, '|')
  if (head.length === 0) throw new OmaiError('value', `soft rule '${text}' has no head`)
  return { body: literals(sides[0] as string, '&'), head }
}

const predicateOf = (t: Term): string => (t.kind === 'compound' ? t.functor : t.kind === 'atom' ? t.name : '')

/**
 * Ground weighted rules into hinge potentials. Every variable of a rule ranges over the constants (all of them, or the
 * list given for that variable's name); an atom's truth is its evidence, 0 if its predicate is closed and it has none,
 * and otherwise an unknown. A ground rule becomes the potential on `max(0, sum of body literals - (k - 1) - sum of head
 * literals)` (a negated literal is `1 - x`); one that no assignment of the unknowns in [0, 1] can violate is dropped.
 *
 * @param rules - The weighted rules.
 * @param constants - The constants every variable ranges over, or the constants of each variable by name.
 * @param evidence - Observed truth values of ground atoms, such as `votes(anna,p)`.
 * @param options - Closed predicates and whether to keep constant violated potentials.
 * @returns The unknown atoms and the ground potentials.
 * @throws OmaiError with code `value` for a rule that does not parse, a negative weight, an evidence value outside [0, 1]
 *   or a variable without constants.
 * @concept probabilistic-soft-logic
 * @index function Ground weighted soft-logic rules into hinge-loss MRF potentials.
 * @example
 * ```ts
 * import { groundSoftLogic } from 'omai-engine/logic'
 * // a(x) is observed at 0.8; b(x) is unknown. The rule a(X) -> b(X) is max(0, 0.8 - b(x)).
 * const g = groundSoftLogic([{ weight: 2, rule: 'a(X) -> b(X)' }], ['x'], { 'a(x)': 0.8 })
 * [g.atoms, g.potentials[0]?.constant, g.potentials[0]?.terms] // => [['b(x)'], 0.8, [[0, -1]]]
 * ```
 */
export function groundSoftLogic(
  rules: readonly SoftRule[],
  constants: readonly string[] | Readonly<Record<string, readonly string[]>>,
  evidence: Readonly<Record<string, number>>,
  options: SoftGroundingOptions = {},
): SoftLogicGrounding {
  for (const [a, v] of Object.entries(evidence))
    if (!(v >= 0 && v <= 1)) throw new OmaiError('value', `evidence for ${a} must be in [0, 1]`)
  const closed = new Set(options.closed ?? [])
  const normalEvidence = new Map(Object.entries(evidence).map(([a, v]) => [termToString(parseTerm(a)), v]))
  const atoms: string[] = []
  const atomIndex = new Map<string, number>()
  const potentials: GroundPotential[] = []
  for (const [r, soft] of rules.entries()) {
    if (!(soft.weight >= 0)) throw new OmaiError('value', 'groundSoftLogic: rule weights must be non-negative')
    const parsed = parseRule(soft.rule)
    const variables = termVariables([...parsed.body, ...parsed.head].map((l) => l.term)).map((v) => v.name)
    const domain = (v: string): readonly string[] => {
      const d = Array.isArray(constants) ? constants : (constants as Readonly<Record<string, readonly string[]>>)[v]
      if (d === undefined) throw new OmaiError('value', `groundSoftLogic: no constants for variable ${v}`)
      return d as readonly string[]
    }
    let substitutions: Map<string, Term>[] = [new Map()]
    for (const v of variables)
      substitutions = substitutions.flatMap((s) => domain(v).map((c) => new Map(s).set(v, atom(c))))
    for (const s of substitutions) {
      const terms = new Map<number, number>()
      let constant = 1 - parsed.body.length
      const add = (l: Literal, sign: number): void => {
        const key = termToString(applySubstitution(l.term, s))
        const known = normalEvidence.get(key) ?? (closed.has(predicateOf(l.term)) ? 0 : undefined)
        if (known !== undefined) {
          constant += sign * (l.negated ? 1 - known : known)
          return
        }
        let index = atomIndex.get(key)
        if (index === undefined) {
          index = atoms.length
          atoms.push(key)
          atomIndex.set(key, index)
        }
        if (l.negated) constant += sign
        terms.set(index, (terms.get(index) ?? 0) + (l.negated ? -sign : sign))
      }
      for (const l of parsed.body) add(l, 1)
      for (const l of parsed.head) add(l, -1)
      const merged = [...terms].filter(([, a]) => a !== 0)
      const reach = constant + merged.reduce((acc, [, a]) => acc + Math.max(0, a), 0)
      if (reach <= 0 || (merged.length === 0 && !options.keepConstant)) continue
      potentials.push({
        weight: soft.weight,
        constant,
        terms: merged,
        squared: soft.squared ?? false,
        label: [
          parsed.body.map((l) => (l.negated ? '~' : '') + termToString(applySubstitution(l.term, s))).join(' & '),
          parsed.head.map((l) => (l.negated ? '~' : '') + termToString(applySubstitution(l.term, s))).join(' | '),
        ].join(' -> '),
        rule: r,
      })
    }
  }
  return { atoms, atomIndex, potentials }
}

/** Options of {@link softLogicWeightsAlgorithm}. */
export interface SoftLogicLearningOptions extends SoftGroundingOptions {
  /** The observed truth values of the unknown atoms to fit (atoms of the grounding without a label are inferred). */
  readonly labels: Readonly<Record<string, number>>
  /** The step size of the weight update (default 0.1). */
  readonly rate?: number
  /** An L2 pull of each weight towards zero (default 0). */
  readonly l2?: number
  /** How the MAP states are computed (default the exact interior-point solver). */
  readonly inference?: HingeMrfOptions
}

/** The state of weight learning. */
export interface SoftLogicLearningState {
  readonly weights: readonly number[]
  readonly iteration: number
  /** The energy of the observed state minus that of the MAP state under the weights before the step (non-negative; zero when the labels are MAP). */
  readonly energyGap: number
  /** The largest change of a weight in the last step. */
  readonly change: number
}

const rulePowers = (potentials: readonly GroundPotential[], y: ArrayLike<number>, rules: number): number[] => {
  const totals = Array.from({ length: rules }, () => 0)
  for (const p of potentials) {
    let value = p.constant
    for (const [i, a] of p.terms) value += a * (y[i] ?? 0)
    const d = Math.max(0, value)
    totals[p.rule] = (totals[p.rule] ?? 0) + (p.squared ? d * d : d)
  }
  return totals
}

/** What {@link softLogicWeightsAlgorithm} writes. */
export interface SoftLogicWeightsChannels {
  readonly energyGap: RealSteps
  readonly change: RealSteps
  readonly weights: TensorSteps<'float64'>
}

/**
 * The channels of {@link softLogicWeightsAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { softLogicWeightsChannels } from 'omai-engine/logic'
 * Object.keys(softLogicWeightsChannels) // => ['energyGap', 'change', 'weights']
 * ```
 */
export const softLogicWeightsChannels: ChannelTable<SoftLogicWeightsChannels> = {
  energyGap: stepChannels.real('energy of the observed state minus that of the MAP state', 'lower'),
  change: stepChannels.real('largest change in a weight in this step'),
  weights: stepChannels.float64('the rule weights', 'rules'),
}

/**
 * Learn the weights of soft-logic rules from observed truth values, one step per iteration: with the current weights
 * find the MAP state, and move each rule's weight along the approximate gradient of the negative log likelihood, the rule's
 * total distance to satisfaction at the observed state minus at the MAP state (Bach et al. 2017, the perceptron-style
 * approximation). Atoms without a label are inferred under the labels (latent variables). Weights stay non-negative.
 *
 * @param rules - The rules with their starting weights.
 * @param constants - The constants of the variables.
 * @param evidence - Observed truth values that are inputs.
 * @param options - The labels to fit, the step size, L2 and the inference settings.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for the errors of {@link groundSoftLogic}.
 * @concept probabilistic-soft-logic
 * @index algorithm Perceptron-style weight learning for soft-logic rules.
 * @example
 * ```ts
 * import { softLogicWeightsAlgorithm } from 'omai-engine/logic'
 * softLogicWeightsAlgorithm([{ weight: 1, rule: 'a(X) -> b(X)' }], ['x'], { 'a(x)': 1 }, { labels: { 'b(x)': 1 } }).name // => 'soft-logic-weights'
 * ```
 */
export function softLogicWeightsAlgorithm(
  rules: readonly SoftRule[],
  constants: readonly string[] | Readonly<Record<string, readonly string[]>>,
  evidence: Readonly<Record<string, number>>,
  options: SoftLogicLearningOptions,
): Algorithm<SoftLogicLearningState, keyof SoftLogicWeightsChannels> {
  const rate = options.rate ?? 0.1
  const l2 = options.l2 ?? 0
  const grounding = { closed: options.closed ?? [], keepConstant: true }
  const normal = (a: string): string => termToString(parseTerm(a))
  const labels = Object.fromEntries(Object.entries(options.labels).map(([a, v]) => [normal(a), v]))
  const joint = groundSoftLogic(rules, constants, evidence, grounding)
  const fixed = groundSoftLogic(rules, constants, { ...evidence, ...labels }, grounding)
  const withWeights = (ps: readonly GroundPotential[], w: readonly number[]): GroundPotential[] =>
    ps.map((p) => ({ ...p, weight: w[p.rule] as number }))
  return {
    name: 'soft-logic-weights',
    config: { rules: rules.map((r) => r.rule), rate, l2 } as Json,
    schema: channels({
      metrics: {
        energyGap: { description: softLogicWeightsChannels.energyGap.description, direction: 'lower' },
        change: { description: softLogicWeightsChannels.change.description, quantity: 'change' },
      },
      tensors: {
        weights: { role: 'param', description: softLogicWeightsChannels.weights.description, shape: ['rules'] },
      },
    }),
    init: () => ({
      weights: rules.map((r) => r.weight),
      iteration: 0,
      energyGap: Number.POSITIVE_INFINITY,
      change: Number.POSITIVE_INFINITY,
    }),
    step: (s) => {
      const map = hingeMrfMap(joint.atoms.length, withWeights(joint.potentials, s.weights), options.inference ?? {})
      const latent = hingeMrfMap(fixed.atoms.length, withWeights(fixed.potentials, s.weights), options.inference ?? {})
      const atMap = rulePowers(joint.potentials, map.y, rules.length)
      const atLabels = rulePowers(fixed.potentials, latent.y, rules.length)
      const weights = s.weights.map((w, r) =>
        Math.max(0, w - rate * ((atLabels[r] as number) - (atMap[r] as number)) - rate * l2 * w),
      )
      const gap = s.weights.reduce((acc, w, r) => acc + w * ((atLabels[r] as number) - (atMap[r] as number)), 0)
      return {
        weights,
        iteration: s.iteration + 1,
        energyGap: gap,
        change: Math.max(0, ...weights.map((w, r) => Math.abs(w - (s.weights[r] as number)))),
      }
    },
    done: (s) => (s.change < 1e-9 ? 'converged' : undefined),
    observe: (s): ObservationOf<SoftLogicWeightsChannels> => ({
      metrics: {
        energyGap: Number.isFinite(s.energyGap) ? s.energyGap : 0,
        change: Number.isFinite(s.change) ? s.change : 0,
      },
      tensors: { weights: { role: 'param', value: [...s.weights] } },
    }),
    serialise: (s) =>
      ({
        ...s,
        energyGap: Number.isFinite(s.energyGap) ? s.energyGap : -1,
        change: Number.isFinite(s.change) ? s.change : -1,
      }) as unknown as Json,
    deserialise: (j) => {
      const s = j as unknown as SoftLogicLearningState
      return {
        ...s,
        energyGap: s.energyGap < 0 ? Number.POSITIVE_INFINITY : s.energyGap,
        change: s.change < 0 ? Number.POSITIVE_INFINITY : s.change,
      }
    },
  }
}

/**
 * Learn soft-logic weights by {@link softLogicWeightsAlgorithm}.
 *
 * @param rules - The rules with their starting weights.
 * @param constants - The constants of the variables.
 * @param evidence - Observed truth values that are inputs.
 * @param options - The labels, step size and inference settings, plus `maxIterations` (default 100) and tracing.
 * @returns The learned weights (in rule order), the final energy gap and the iterations run.
 * @throws OmaiError with code `value` for the errors of {@link groundSoftLogic}.
 * @concept probabilistic-soft-logic
 * @index function Learn soft-logic rule weights from observed truth values.
 * @example
 * ```ts
 * import { learnSoftLogicWeights } from 'omai-engine/logic'
 * // With squared hinges and a = 1 the MAP value of b is w1 / (w1 + w2); the label 0.75 asks for w1 = 3 w2.
 * const rules = [
 *   { weight: 1, rule: 'a(X) -> b(X)', squared: true },
 *   { weight: 1, rule: '-> ~b(X)', squared: true },
 * ]
 * const r = learnSoftLogicWeights(rules, ['x'], { 'a(x)': 1 }, { labels: { 'b(x)': 0.75 }, rate: 0.5, maxIterations: 300 })
 * Math.round(((r.weights[0] ?? 0) / (r.weights[1] ?? 1)) * 10) / 10 // => 3
 * ```
 */
export function learnSoftLogicWeights(
  rules: readonly SoftRule[],
  constants: readonly string[] | Readonly<Record<string, readonly string[]>>,
  evidence: Readonly<Record<string, number>>,
  options: SoftLogicLearningOptions & { readonly maxIterations?: number } & Partial<
      Pick<RunOptions, 'tracer' | 'policy' | 'parent' | 'runId'>
    >,
): { readonly weights: readonly number[]; readonly energyGap: number; readonly iterations: number } {
  const { maxIterations, tracer, policy, parent, runId, ...learning } = options
  const { state } = runAlgorithm(softLogicWeightsAlgorithm(rules, constants, evidence, learning), {
    ...(tracer === undefined ? {} : { tracer }),
    ...(policy === undefined ? {} : { policy }),
    ...(parent === undefined ? {} : { parent }),
    ...(runId === undefined ? {} : { runId }),
    maxSteps: maxIterations ?? 100,
  })
  return { weights: state.weights, energyGap: state.energyGap, iterations: state.iteration }
}
