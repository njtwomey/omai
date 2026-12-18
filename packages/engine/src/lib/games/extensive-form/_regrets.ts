// Regret matching, policy averages and the trace channels shared by the CFR family.
import {
  channels,
  divergedIfNotFinite,
  type Observation,
  type ObservationOf,
  type RealSteps,
  type TensorSteps,
  type TraceSchema,
} from '../../trace/index.ts'
import { TERMINAL, tablePolicy } from './_tree.ts'
import { exploitability } from './best-response.ts'
import type { GameTree } from './tree.ts'

/**
 * The verdict of the CFR family on its regrets. A payoff that is not a number ends the run at once. An infinite payoff
 * leaves the regrets of the information sets that meet it non-finite while the others go on learning, so the run ends
 * only when none is left; with finite payoffs any regret that is not finite ends it.
 */
export function regretVerdict(tree: GameTree): (regrets: readonly Float64Array[]) => 'diverged' | undefined {
  const payoffs = tree.nodes.flatMap((n) => (n.player === TERMINAL ? [n.returns] : []))
  if (payoffs.some((r) => r.some(Number.isNaN))) return () => 'diverged'
  if (payoffs.every((r) => r.every(Number.isFinite))) return (regrets) => divergedIfNotFinite(regrets)
  // A regret of -Infinity says never to take the action; NaN or +Infinity leaves nothing to match on.
  const lost = (r: Float64Array): boolean => r.some((v) => Number.isNaN(v) || v === Number.POSITIVE_INFINITY)
  return (regrets) => (regrets.length > 0 && regrets.every(lost) ? 'diverged' : undefined)
}

/** Regret matching on cumulative regrets: proportional to the positive part, uniform when none is positive. */
export function regretMatch(r: Float64Array): Float64Array {
  let total = 0
  for (const v of r) if (v > 0) total += v
  return total > 0 ? r.map((v) => (v > 0 ? v / total : 0)) : new Float64Array(r.length).fill(1 / r.length)
}

/** The average policy: the policy sums normalised, uniform where they are zero. */
export function averageOf(sums: readonly Float64Array[]): Float64Array[] {
  return sums.map((s) => {
    let total = 0
    for (const v of s) total += v
    return total > 0 ? s.map((v) => v / total) : new Float64Array(s.length).fill(1 / s.length)
  })
}

/** The channels of the CFR family. */
export const CFR_SCHEMA: TraceSchema = channels({
  metrics: {
    exploitability: { description: 'exploitability of the average policy', direction: 'lower', quantity: 'gap' },
    averageRegret: {
      description: 'sum over information sets of the largest positive cumulative regret, over iterations',
      direction: 'lower',
    },
  },
  tensors: {
    regrets: { role: 'state', description: 'cumulative regrets, information sets in tree order', shape: ['actions'] },
    average: { role: 'state', description: 'the average policy, information sets in tree order', shape: ['actions'] },
    current: { role: 'state', description: 'the current policy, information sets in tree order', shape: ['actions'] },
  },
})

/** What every regret method writes; the channel table of each lists at least these. */
export interface CfrObserved {
  readonly exploitability: RealSteps
  readonly averageRegret: RealSteps
  readonly regrets: TensorSteps<'float64'>
  readonly average: TensorSteps<'float64'>
  readonly current: TensorSteps<'float64'>
}

/**
 * Exploitability, average regret, and the regrets, average policy and current policy flattened in tree order. A method
 * that keeps no current policy passes none, and the one its regrets give by regret matching is written.
 */
export function cfrObservation<V extends CfrObserved>(
  tree: GameTree,
  t: number,
  regrets: readonly Float64Array[],
  sums: readonly Float64Array[],
  current?: readonly ArrayLike<number>[],
): ObservationOf<V>
export function cfrObservation(
  tree: GameTree,
  t: number,
  regrets: readonly Float64Array[],
  sums: readonly Float64Array[],
  current: readonly ArrayLike<number>[] = regrets.map(regretMatch),
): Observation {
  const average = averageOf(sums)
  let bound = 0
  for (const r of regrets) {
    let top = 0
    for (const v of r) top = Math.max(top, v)
    bound += top
  }
  const flat = (xs: readonly ArrayLike<number>[]): number[] => xs.flatMap((x) => Array.from(x))
  const observed: ObservationOf<CfrObserved> = {
    metrics: { exploitability: exploitability(tree, tablePolicy(tree, average)), averageRegret: t > 0 ? bound / t : 0 },
    tensors: {
      regrets: { role: 'state', value: flat(regrets) },
      average: { role: 'state', value: flat(average) },
      current: { role: 'state', value: flat(current) },
    },
  }
  return observed
}
