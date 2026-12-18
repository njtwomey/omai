/**
 * Partial information decomposition (Williams and Beer 2010): how the information that two sources S1 and S2 carry about
 * a target T splits into what both carry (redundancy), what only the first carries and what only the second carries
 * (unique informations), and what only the two together carry (synergy). Mutual information fixes three sums,
 * I(S1; T), I(S2; T) and I(S1, S2; T), for four unknowns; each measure of redundancy closes the system. Here: the
 * Williams-Beer I_min (the least specific information of the two sources, averaged over the target), the minimum
 * mutual information of Barrett, and the BROJA unique information of Bertschinger and others, which minimises
 * I(T; S1 | S2) over the distributions that keep the two pairwise marginals, as an algorithm that alternates two
 * projections and can be watched converge. The tables have axes (source 1, source 2, target).
 */

import { OmaiError } from '../base/index.ts'
import {
  abs,
  div,
  fromStorage,
  greater,
  item,
  log,
  max,
  minimum,
  mul,
  reshape,
  sub,
  sum,
  type TensorLike,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  contractSchema,
  defineContract,
  divergedIfNotFinite,
  event,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  tensor,
  valueTypes,
} from '../trace/index.ts'
import { float, inBase, logOfBase, normaliseAlong } from './_shared.ts'
import { conditionalMutualInformation, mutualInformation, type TableOptions } from './discrete.ts'

const LN2 = Math.LN2

/** The measures of redundancy: Williams and Beer's I_min, Barrett's minimum mutual information, BROJA's optimum. */
export type PidMeasure = 'williamsBeer' | 'mmi' | 'broja'

/** The four parts of what two sources say about a target, with the three mutual informations they add up to. */
export interface PartialInformation {
  /** The measure of redundancy that closed the system. */
  readonly measure: PidMeasure
  /** What each source carries about the target alone. */
  readonly redundancy: number
  /** What only the first source carries. */
  readonly uniqueFirst: number
  /** What only the second source carries. */
  readonly uniqueSecond: number
  /** What only the two together carry. */
  readonly synergy: number
  /** I(S1; T). */
  readonly informationFirst: number
  /** I(S2; T). */
  readonly informationSecond: number
  /** I(S1, S2; T): the four parts add up to this. */
  readonly informationJoint: number
}

/** Options of {@link partialInformation}. */
export interface PartialInformationOptions {
  /** The measure of redundancy (default `'williamsBeer'`). */
  readonly measure?: PidMeasure
  /** Logarithm base (default 2: bits, the unit of the literature). */
  readonly base?: number
  /** BROJA: stop when the unique information changes by less than this (bits) in a step (default 1e-8). */
  readonly tolerance?: number
  /** BROJA: the most steps (default 20000). */
  readonly maxSteps?: number
}

/** A normalised table with axes (source 1, source 2, target). */
function decomposable(joint: TensorLike, name: string): Value {
  const p = float(joint)
  if (p.shape.length !== 3)
    throw new OmaiError(
      'shape',
      `${name}: expected a table [source 1, source 2, target], got shape [${p.shape.join(', ')}]`,
    )
  const cells = toFlat(p)
  const total = cells.reduce((a, b) => a + b, 0)
  if (cells.some((x) => !(x >= 0)) || !(total > 0))
    throw new OmaiError('value', `${name}: the table must be non-negative and not all zero`)
  return normaliseAlong(p)
}

/** The specific information I(T = t; S) = sum over s of p(s | t) log(p(s | t) / p(s)), in nats, for each target value. */
function specificNats(p: Value, source: 0 | 1): Value {
  const pst = sum(p, source === 0 ? 1 : 0)
  const ps = sum(pst, 1, true)
  const pt = sum(pst, 0, true)
  const positive = greater(pst, 0)
  const ratio = where(positive, div(pst, where(positive, mul(ps, pt), 1)), 1)
  const mass = sum(pst, 0)
  const present = greater(mass, 0)
  return where(present, div(sum(mul(pst, log(ratio)), 0), where(present, mass, 1)), 0)
}

/** I(S1; T), I(S2; T) and I(S1, S2; T) of a normalised table, in nats. */
function informations(p: Value): { readonly first: number; readonly second: number; readonly joint: number } {
  const [n1, n2, nt] = p.shape as [number, number, number]
  return {
    first: item(mutualInformation(sum(p, 1))),
    second: item(mutualInformation(sum(p, 0))),
    joint: item(mutualInformation(reshape(p, [n1 * n2, nt]))),
  }
}

function record(
  measure: PidMeasure,
  redundancy: number,
  info: { readonly first: number; readonly second: number; readonly joint: number },
  base: number | undefined,
): PartialInformation {
  const unit = logOfBase(base)
  return {
    measure,
    redundancy: redundancy / unit,
    uniqueFirst: (info.first - redundancy) / unit,
    uniqueSecond: (info.second - redundancy) / unit,
    synergy: (info.joint - info.first - info.second + redundancy) / unit,
    informationFirst: info.first / unit,
    informationSecond: info.second / unit,
    informationJoint: info.joint / unit,
  }
}

/**
 * The specific information of a source about each value of the target, I(T = t; S) = sum over s of p(s | t)
 * log(p(s | t) / p(s)): how much seeing the source helps when the target is t. Its average over t is the mutual
 * information I(S; T), and the Williams-Beer redundancy averages the lesser of the two sources' values.
 *
 * @param joint - A table `[source 1, source 2, target]` of probabilities or counts.
 * @param source - Which source, 0 for the first and 1 for the second.
 * @param options - The logarithm base (default 2).
 * @returns The specific information of each target value, one entry per value of the target.
 * @throws OmaiError with code `shape` unless the table has three axes, `value` for a negative table.
 * @concept partial-information-decomposition
 * @index function Specific information of a source about each target value.
 * @example
 * ```ts
 * import { specificInformation } from 'omai-engine/information'
 * import { toArray } from 'omai-engine/tensor'
 * // The target is the AND of two fair bits: seeing the first source helps little when the target is 0, and a bit when it is 1.
 * const and = [[[1, 0], [1, 0]], [[1, 0], [0, 1]]]
 * toArray(specificInformation(and, 0)).map((x) => Math.round(x * 1e4) / 1e4) // => [0.0817, 1]
 * ```
 */
export function specificInformation(joint: TensorLike, source: 0 | 1, options: TableOptions = {}): Value {
  if (source !== 0 && source !== 1) throw new OmaiError('value', 'specificInformation: the source is 0 or 1')
  return inBase(specificNats(decomposable(joint, 'specificInformation'), source), options.base ?? 2)
}

/** The Williams-Beer redundancy of a normalised table, in nats. */
function minimumNats(p: Value): number {
  const pt = sum(p, [0, 1])
  return item(sum(mul(pt, minimum(specificNats(p, 0), specificNats(p, 1)))))
}

/** Options of {@link brojaAlgorithm}. */
export interface BrojaOptions {
  /** Stop when the unique information changes by less than this (bits) in a step (default 1e-8). */
  readonly tolerance?: number
  /** The most proportional-fitting sweeps per step (default 200), which end sooner when the marginals match. */
  readonly sweeps?: number
}

/** State of {@link brojaAlgorithm}. */
export interface BrojaState {
  /** The distribution Q over (source 1, source 2, target), row-major. */
  readonly q: Float64Array
  /** The unique information of the first source, I_Q(T; S1 | S2), in nats. */
  readonly unique: number
  /** The decrease of it in the last step, in nats. */
  readonly change: number
  /** The largest deviation of a pairwise marginal of Q from the data's. */
  readonly violation: number
  /** Steps so far. */
  readonly iteration: number
}

/** The paths of {@link brojaAlgorithm}. */
export type BrojaPath =
  | 'pid/unique'
  | 'pid/redundancy'
  | 'pid/uniqueSecond'
  | 'pid/synergy'
  | 'pid/change'
  | 'pid/violation'
  | 'pid/q'
  | 'pid/converged'

/** The log contract of {@link brojaAlgorithm}. */
export const brojaContract: Contract<BrojaState, BrojaPath> = defineContract({
  'pid/unique': scalar({
    description: 'the unique information of the first source, I_Q(T; S1 | S2), which the algorithm minimises',
    unit: 'bits',
    direction: 'lower',
    quantity: 'objective',
  }),
  'pid/redundancy': scalar({
    description: 'the redundancy of Q: I(S1; T) less the unique information',
    unit: 'bits',
    direction: 'higher',
  }),
  'pid/uniqueSecond': scalar({
    description: 'the unique information of the second source, I_Q(T; S2 | S1)',
    unit: 'bits',
  }),
  'pid/synergy': scalar({
    description: 'the synergy of Q: I(S1, S2; T) less I_Q(S1, S2; T)',
    unit: 'bits',
    direction: 'higher',
  }),
  'pid/change': scalar({
    description: 'the decrease of the unique information in the step',
    unit: 'bits',
    direction: 'lower',
    quantity: 'change',
  }),
  'pid/violation': scalar({
    description: 'the largest deviation of a pairwise marginal of Q from the data, which the projection drives to zero',
    direction: 'lower',
    quantity: 'residual',
  }),
  'pid/q': tensor({
    role: 'state',
    shape: ['s1', 's2', 't'],
    description: 'the distribution Q that has the data pairwise marginals and the least I_Q(T; S1 | S2) found so far',
  }),
  'pid/converged': event({
    description: 'the unique information stopped changing',
    context: { iteration: 'the step at which it stopped changing' },
  }),
})

/** One record of the `pid/converged` channel. */
export type BrojaConverged = { readonly iteration: number }

/** What {@link brojaAlgorithm} writes. */
export interface BrojaChannels {
  readonly 'pid/unique': RealSteps
  readonly 'pid/redundancy': RealSteps
  readonly 'pid/uniqueSecond': RealSteps
  readonly 'pid/synergy': RealSteps
  readonly 'pid/change': RealSteps
  readonly 'pid/violation': RealSteps
  readonly 'pid/q': TensorSteps<'float64'>
  readonly 'pid/converged': Stepped<readonly BrojaConverged[]>
}

/**
 * The channels of {@link brojaAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { brojaChannels } from 'omai-engine/information'
 * Object.keys(brojaChannels).length // => 8
 * ```
 */
export const brojaChannels: ChannelTable<BrojaChannels> = {
  'pid/unique': stepChannels.real(brojaContract['pid/unique'].description, 'lower'),
  'pid/redundancy': stepChannels.real(brojaContract['pid/redundancy'].description, 'higher'),
  'pid/uniqueSecond': stepChannels.real(brojaContract['pid/uniqueSecond'].description),
  'pid/synergy': stepChannels.real(brojaContract['pid/synergy'].description, 'higher'),
  'pid/change': stepChannels.real(brojaContract['pid/change'].description, 'lower'),
  'pid/violation': stepChannels.real(brojaContract['pid/violation'].description, 'lower'),
  'pid/q': stepChannels.float64(brojaContract['pid/q'].description, 's1', 's2', 't'),
  'pid/converged': stepChannel(
    brojaContract['pid/converged'].description,
    valueTypes.record({ iteration: valueTypes.integer() }),
  ),
}

/** a / b where b is positive, 0 elsewhere. */
function quotient(a: Value, b: Value): Value {
  const positive = greater(b, 0)
  return where(positive, div(a, where(positive, b, 1)), 0)
}

/**
 * The BROJA partial information decomposition (Bertschinger, Rauh, Olbrich, Jost and Ay 2014) as an algorithm: the unique
 * information of the first source is the least I_Q(T; S1 | S2) over the distributions Q that give the same (S1, T) and
 * (S2, T) marginals as the data. That is the least I_Q(S1, S2; T) over those distributions, a minimum of one divergence
 * over two convex sets, found by Csiszar and Tusnady's alternating minimisation: each step replaces Q by the
 * I-projection of P(t) Q(s1, s2) (the target made independent of the sources) onto the distributions with the data
 * marginals, which iterative proportional fitting computes. The unique information never increases and the marginal
 * deviation stays near zero; the redundancy, the other unique information and the synergy follow from it and are on the
 * tape at every step. The state serialises.
 *
 * @param joint - A table `[source 1, source 2, target]` of probabilities or counts.
 * @param options - The tolerance and the fitting sweeps per step.
 * @returns The algorithm; it converges when the unique information stops changing.
 * @throws OmaiError with code `shape` unless the table has three axes, `value` for a negative table.
 * @concept partial-information-decomposition
 * @index algorithm BROJA partial information decomposition by alternating minimisation.
 * @example
 * ```ts
 * import { brojaAlgorithm } from 'omai-engine/information'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // The target is the pair of the sources: each source carries its own bit and nothing is shared.
 * const copy = [[[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]]]
 * const run = runAlgorithm(brojaAlgorithm(copy), { maxSteps: 100 })
 * Math.round((run.state.unique / Math.LN2) * 1e6) / 1e6 // => 1
 * ```
 */
export function brojaAlgorithm(joint: TensorLike, options: BrojaOptions = {}): Algorithm<BrojaState, BrojaPath> {
  const p = decomposable(joint, 'brojaAlgorithm')
  const shape = p.shape as [number, number, number]
  const tolerance = options.tolerance ?? 1e-8
  const sweeps = options.sweeps ?? 200
  if (!(tolerance >= 0)) throw new OmaiError('value', 'brojaAlgorithm: the tolerance must not be negative')
  if (!(Number.isInteger(sweeps) && sweeps >= 1))
    throw new OmaiError('value', 'brojaAlgorithm: need at least one sweep')
  const p13 = sum(p, 1, true)
  const p23 = sum(p, 0, true)
  const pt = sum(p, [0, 1], true)
  const info = informations(p)
  const asValue = (q: Float64Array): Value => fromStorage(q, shape, 'float64')
  const uniqueOf = (q: Value): number => item(conditionalMutualInformation(transpose(q, [0, 2, 1])))
  const violationOf = (q: Value): number =>
    Math.max(item(max(abs(sub(sum(q, 1, true), p13)))), item(max(abs(sub(sum(q, 0, true), p23)))))
  const state = (q: Value, change: number, iteration: number): BrojaState => ({
    q: Float64Array.from(toFlat(q)),
    unique: uniqueOf(q),
    change,
    violation: violationOf(q),
    iteration,
  })
  return {
    name: 'information/broja-pid',
    config: { tolerance, sweeps, shape },
    schema: contractSchema(brojaContract),
    init: () => state(quotient(mul(p13, p23), pt), Number.POSITIVE_INFINITY, 0),
    step: (s, ctx) => {
      let fitted = mul(sum(asValue(s.q), 2, true), pt)
      for (let sweep = 0; sweep < sweeps; sweep++) {
        fitted = mul(fitted, quotient(p13, sum(fitted, 1, true)))
        const q23 = sum(fitted, 0, true)
        if (item(max(abs(sub(q23, p23)))) <= 1e-13) break
        fitted = mul(fitted, quotient(p23, q23))
      }
      const next = state(fitted, 0, s.iteration + 1)
      const change = s.unique - next.unique
      if (Math.abs(change) <= tolerance * LN2) ctx.emit('pid/converged', { iteration: next.iteration })
      return { ...next, change }
    },
    done: (s) => divergedIfNotFinite(s.unique) ?? (Math.abs(s.change) <= tolerance * LN2 ? 'converged' : undefined),
    observe: (s): ObservationOf<BrojaChannels> => {
      const redundancy = info.first - s.unique
      return {
        metrics: {
          'pid/unique': s.unique / LN2,
          'pid/redundancy': redundancy / LN2,
          'pid/uniqueSecond': (info.second - redundancy) / LN2,
          'pid/synergy': (info.joint - info.second - s.unique) / LN2,
          'pid/change': Number.isFinite(s.change) ? s.change / LN2 : 0,
          'pid/violation': s.violation,
        },
        tensors: { 'pid/q': { role: 'state', value: s.q, shape } },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as BrojaState,
  }
}

/**
 * The partial information decomposition of what two sources say about a target: redundancy, the unique information of
 * each source and synergy, which add up to I(S1, S2; T), with the redundancy given by the chosen measure. Williams-Beer
 * I_min (the default) averages over the target values the lesser specific information of the two sources; the minimum
 * mutual information takes the lesser of I(S1; T) and I(S2; T), so the source with less information has none that is
 * unique; BROJA takes the redundancy that is left when the unique information is as small as the pairwise marginals
 * allow, found by {@link brojaAlgorithm}. The measures disagree where the sources carry different information in the
 * same amount: Williams-Beer calls two sources that each copy one bit of a pair redundant, BROJA calls it unique.
 *
 * @param joint - A table `[source 1, source 2, target]` of probabilities or counts, such as one from {@link countTable}.
 * @param options - The measure, the logarithm base (default 2) and the BROJA tolerance and step limit.
 * @returns The four parts and the three mutual informations.
 * @throws OmaiError with code `shape` unless the table has three axes, `value` for a negative table or an unknown measure.
 * @concept partial-information-decomposition
 * @index function Partial information decomposition of two sources about a target.
 * @example
 * ```ts
 * import { partialInformation } from 'omai-engine/information'
 * // The target is the exclusive or of two fair bits: neither source says anything alone, together they say one bit.
 * const xor = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]
 * const { redundancy, synergy } = partialInformation(xor)
 * [Math.round(redundancy * 1e9) / 1e9, Math.round(synergy * 1e9) / 1e9] // => [0, 1]
 * ```
 */
export function partialInformation(joint: TensorLike, options: PartialInformationOptions = {}): PartialInformation {
  const measure = options.measure ?? 'williamsBeer'
  const p = decomposable(joint, 'partialInformation')
  const info = informations(p)
  const base = options.base ?? 2
  if (measure === 'williamsBeer') return record(measure, minimumNats(p), info, base)
  if (measure === 'mmi') return record(measure, Math.min(info.first, info.second), info, base)
  if (measure !== 'broja') throw new OmaiError('value', `partialInformation: unknown measure ${String(measure)}`)
  const algorithm = brojaAlgorithm(p, options.tolerance === undefined ? {} : { tolerance: options.tolerance })
  const run = runAlgorithm(algorithm, { maxSteps: options.maxSteps ?? 20000 })
  return record(measure, info.first - run.state.unique, info, base)
}

/** The gates whose decompositions are known: {@link pidGate}. */
export type PidGateName = 'and' | 'xor' | 'copy' | 'unique' | 'redundant'

/** What a gate decomposes into, in bits. */
export interface PidAtoms {
  readonly redundancy: number
  readonly uniqueFirst: number
  readonly uniqueSecond: number
  readonly synergy: number
}

/** A gate: its table and the decomposition of each measure. */
export interface PidGate {
  /** The joint table of two fair independent bits and the gate's output, axes (source 1, source 2, target). */
  readonly joint: Value
  /** The decomposition (bits) under Williams-Beer I_min. */
  readonly williamsBeer: PidAtoms
  /** The decomposition (bits) under BROJA. */
  readonly broja: PidAtoms
}

/** The redundancy of the AND gate: I(S; T) = h(1/4) - 1/2 bits, the same under every measure. */
const AND_REDUNDANCY = 0.8112781244591328 - 0.5

/**
 * A logic gate with a known decomposition, for tests and demonstrations: two fair independent bits as sources and a
 * target computed from them, with the decomposition that Williams-Beer and BROJA give (from the literature: Williams and
 * Beer 2010, Bertschinger and others 2014). The target is the AND of the sources, their exclusive or, the pair of both
 * (copy), the first source alone (unique) or a copy of both when they are equal (redundant).
 *
 * @param name - The gate.
 * @returns The table and the two decompositions.
 * @throws OmaiError with code `value` for an unknown gate.
 * @concept partial-information-decomposition
 * @index table Logic gates with known partial information decompositions.
 * @example
 * ```ts
 * import { pidGate } from 'omai-engine/information'
 * pidGate('copy').broja // => { redundancy: 0, uniqueFirst: 1, uniqueSecond: 1, synergy: 0 }
 * ```
 */
export function pidGate(name: PidGateName): PidGate {
  const none: PidAtoms = { redundancy: 0, uniqueFirst: 0, uniqueSecond: 0, synergy: 0 }
  switch (name) {
    case 'and': {
      const atoms = { redundancy: AND_REDUNDANCY, uniqueFirst: 0, uniqueSecond: 0, synergy: 0.5 }
      return {
        joint: float([
          [
            [1, 0],
            [1, 0],
          ],
          [
            [1, 0],
            [0, 1],
          ],
        ]),
        williamsBeer: atoms,
        broja: atoms,
      }
    }
    case 'xor': {
      const atoms = { ...none, synergy: 1 }
      return {
        joint: float([
          [
            [1, 0],
            [0, 1],
          ],
          [
            [0, 1],
            [1, 0],
          ],
        ]),
        williamsBeer: atoms,
        broja: atoms,
      }
    }
    case 'copy':
      return {
        joint: float([
          [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
          ],
          [
            [0, 0, 1, 0],
            [0, 0, 0, 1],
          ],
        ]),
        williamsBeer: { redundancy: 1, uniqueFirst: 0, uniqueSecond: 0, synergy: 1 },
        broja: { redundancy: 0, uniqueFirst: 1, uniqueSecond: 1, synergy: 0 },
      }
    case 'unique': {
      const atoms = { ...none, uniqueFirst: 1 }
      return {
        joint: float([
          [
            [1, 0],
            [1, 0],
          ],
          [
            [0, 1],
            [0, 1],
          ],
        ]),
        williamsBeer: atoms,
        broja: atoms,
      }
    }
    case 'redundant': {
      const atoms = { ...none, redundancy: 1 }
      return {
        joint: float([
          [
            [1, 0],
            [0, 0],
          ],
          [
            [0, 0],
            [0, 1],
          ],
        ]),
        williamsBeer: atoms,
        broja: atoms,
      }
    }
    default:
      throw new OmaiError('value', `pidGate: unknown gate ${String(name)}`)
  }
}
