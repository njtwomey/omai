// Why a method that minimises with L-BFGS ended `converged`: L-BFGS also ends so when no step lowers the objective any
// further while the gradient is still above its tolerance, and the reason must not claim that the gradient test was met.

import { type StopReason, toleranceStop } from '../../../trace/index.ts'

export function gradientEndReason(largest: number, tolerance: number): StopReason {
  return toleranceStop(
    largest <= tolerance
      ? 'the largest component of the gradient fell below the tolerance'
      : 'no step lowers the objective any further, with the largest component of the gradient above the tolerance',
    largest,
    tolerance,
  )
}
