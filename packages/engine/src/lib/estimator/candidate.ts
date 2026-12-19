/**
 * A search's candidate and the estimator made from it, for every domain that searches over hyperparameters. A
 * composite's steps are addressed by `step.param` names; a value with knobs of its own (a union: a solver, a kernel) is
 * one hyperparameter and goes to `with` whole, since no estimator reads `solver.kind`.
 */

import { OmaiError } from '../base/index.ts'
import type { Space, SpaceValue } from '../space/index.ts'
import { type Estimator, type Fitted, type Hyper, isEstimator } from './estimator.ts'

/**
 * The names a candidate drawn from a space changes: those inside a dict are a composite's `step.param`.
 *
 * @param space - The space the candidate was drawn from.
 * @param value - The candidate.
 * @returns The changes to give `with`, by name.
 * @example
 * ```ts
 * import { candidateOf } from 'omai-engine/estimator'
 * import { dict, real } from 'omai-engine/space'
 * candidateOf(dict({ scaler: dict({ by: real(0, 1) }), alpha: real(0, 1) }), { scaler: { by: 0.5 }, alpha: 0.1 })
 * // => { 'scaler.by': 0.5, alpha: 0.1 }
 * ```
 */
export function candidateOf(space: Space, value: SpaceValue): Record<string, unknown> {
  const record = value as Readonly<Record<string, SpaceValue>>
  if (space.kind !== 'dict') return record
  return Object.fromEntries(
    Object.entries(record).flatMap(([name, v]) => {
      const child = space.spaces[name] as Space
      return child.kind === 'dict'
        ? Object.entries(candidateOf(child, v)).map(([inner, w]) => [`${name}.${inner}`, w])
        : [[name, v]]
    }),
  )
}

/** A dotted name that no composite routed: it sits in a `hyper` as it was written, and nothing reads it. */
function unrouted(value: unknown): string | undefined {
  if (Array.isArray(value)) {
    if (typeof value[0] === 'number') return undefined
    return value.map(unrouted).find((name) => name !== undefined)
  }
  if (!isEstimator(value)) return undefined
  const hyper = value.hyper as Readonly<Record<string, unknown>>
  return Object.keys(hyper).find((name) => name.includes('.')) ?? unrouted(Object.values(hyper))
}

/**
 * `estimator.with(changes)`, refusing a dotted name that changed nothing.
 *
 * @param estimator - The estimator.
 * @param changes - The changes, by name (`step.param` for a composite's steps).
 * @returns The changed estimator.
 * @throws OmaiError with code `value` when a dotted name changed nothing.
 * @example
 * ```ts
 * import { withCandidate } from 'omai-engine/estimator'
 * import { kNeighboursClassifier } from 'omai-engine/learn'
 * withCandidate(kNeighboursClassifier(), { nNeighbors: 3 }).hyper.nNeighbors // => 3
 * ```
 */
export function withCandidate<H extends Hyper, F extends Fitted>(
  estimator: Estimator<H, F>,
  changes: Readonly<Record<string, unknown>>,
): Estimator<H, F> {
  const next = estimator.with(changes)
  const name = Object.keys(changes).some((n) => n.includes('.')) ? unrouted(next) : undefined
  if (name !== undefined)
    throw new OmaiError(
      'value',
      `${estimator.name}: nothing reads '${name}'. 'step.param' names are for the steps of a composite; a value with ` +
        `knobs is one hyperparameter, so give it whole, such as { solver: { kind: 'newton' } }`,
    )
  return next
}
