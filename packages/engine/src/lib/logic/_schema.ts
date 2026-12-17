/**
 * The schema of a weight learner that runs a logged solver and logs a contract of its own, for a run outside a session.
 */

import type { SpaceValue } from '../space/index.ts'
import { type Contract, channels, type TraceSchema, withContract } from '../trace/index.ts'

/**
 * The contract's paths as the run declares them: tensors with the role `ctx.log` gives them, and the learning rate only
 * for the solver mode that has one.
 *
 * @param contract - The learner's contract, the solver's paths spread into it.
 * @param solver - The solver's configuration.
 * @returns The schema.
 */
export function solverFitSchema<S>(contract: Contract<S>, solver: SpaceValue): TraceSchema {
  const schema = withContract(channels({}), contract)
  if ((solver as { readonly kind?: string }).kind === 'gradient') return schema
  const { 'solver/lr': _lr, ...metrics } = schema.metrics
  return { ...schema, metrics }
}
