// Ensembles of base-estimator fits, one fit per step (not exported from the domain): the algorithm the multiclass,
// multilabel and multi-output wrappers share, the small readers of a fitted binary base they all use, and the check of
// an inner fit that every wrapper of a base estimator ends on.
import type { Json } from '../base/index.ts'
import type { Estimator, Fitted, LearnData } from '../estimator/estimator.ts'
import { fittedEnd, innerFitOptions, type MemberEnd, membersEnd } from '../estimator/members.ts'
import { foldIn, type Key } from '../random/index.ts'
import { asTensor, fromStorage, sliceAxis, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Algorithm, channelSchema, type RunHandle } from '../trace/index.ts'
import { type ProblemCounterChannels, problemCounterChannels } from './channels.ts'

/** The reason of a run that ends `diverged` because an inner fit of its base estimator did. */
export const BROKEN_BASE = 'a fit of the base estimator gives values that are not numbers'

/**
 * Whether a fit of a base estimator broke down: its scores on the first few rows are all not numbers. An inner fit keeps
 * no run status (`explain: false`), and a network whose training diverged still returns parameters. One row without a
 * score (no neighbour in range, say) is not a broken fit.
 */
export function brokenFit(estimator: Estimator, params: Json, x: TensorLike): boolean {
  // The rows go to the base in the form the caller gave them.
  const head: TensorLike = Array.isArray(x)
    ? (x.slice(0, 8) as TensorLike)
    : (sliceAxis(x, 0, 0, Math.min(8, asTensor(x).shape[0] ?? 0)) as Tensor)
  const f = estimator.revive(params)
  const score = f.decisionFunction ?? f.predictProba ?? f.predict
  return score !== undefined && toFlat(asTensor(score(head) as TensorLike)).every(Number.isNaN)
}

/**
 * The state of a staged ensemble: the plan of the problems, the fitted parameters of those solved so far, and how each
 * member's fit ended (`null` for a problem answered without a fit, or a member whose fit has no tape).
 */
export type StagedState<Plan extends Json> = {
  readonly plan: Plan
  readonly models: Json[]
  readonly ends: (MemberEnd | null)[]
}

/** What a wrapper declares about its problems. */
export interface StagedSpec<Plan extends Json> {
  readonly name: string
  /** The plan (which problems, in which order), chosen from the run's key. */
  plan(key: Key): Plan
  /** The number of problems in a plan. */
  total(plan: Plan): number
  /** The data of problem `index`. */
  stage(plan: Plan, index: number): LearnData
  /** A problem with nothing to learn (a constant label) answered directly, as the parameters standing in for a fit. */
  fixed?(plan: Plan, index: number): Json | undefined
  /** The estimator that solves problem `index`, when it is not the wrapper's own (an ensemble whose members differ). */
  estimator?(plan: Plan, index: number): Estimator
}

/**
 * A staged ensemble as an algorithm: the plan at the start with its first problem solved (so there is a model to
 * look at), then one problem fitted by the base estimator per step, each member's run nested under the ensemble's. It
 * ends as the worst of its members (`membersEnd`): converged only when every member converged, completed with a
 * member's reason when one stopped short of it, and diverged when one broke down. It logs the metric `problems`.
 */
export function stagedAlgorithm<Plan extends Json>(
  estimator: Estimator,
  spec: StagedSpec<Plan>,
): Algorithm<StagedState<Plan>, keyof ProblemCounterChannels> {
  const solve = (plan: Plan, index: number, key: Key, parent: RunHandle | undefined): [Json, MemberEnd | null] => {
    const fixed = spec.fixed?.(plan, index)
    if (fixed !== undefined) return [fixed, null]
    const member = spec.estimator?.(plan, index) ?? estimator
    const fitted = member.fit(spec.stage(plan, index), innerFitOptions({}, key, parent))
    return [fitted.params, fittedEnd(fitted) ?? null]
  }
  return {
    name: spec.name,
    config: { base: estimator.name },
    schema: channelSchema(problemCounterChannels),
    init: (key, _watching, run) => {
      const plan = spec.plan(key)
      const [model, end] = solve(plan, 0, foldIn(key, 0), run)
      return { plan, models: [model], ends: [end] }
    },
    step: (s, ctx) => {
      const [model, end] = solve(s.plan, s.models.length, ctx.key, ctx.run)
      return { plan: s.plan, models: [...s.models, model], ends: [...s.ends, end] }
    },
    // Every problem is solved first, so that the parameters are whole; one broken fit then spoils the ensemble.
    done: (s) => {
      if (s.models.length < spec.total(s.plan)) return undefined
      const broken = s.models.some((model, i) => {
        if (spec.fixed?.(s.plan, i) !== undefined) return false
        return brokenFit(spec.estimator?.(s.plan, i) ?? estimator, model, spec.stage(s.plan, i).x)
      })
      if (broken) return 'diverged'
      return membersEnd(s.ends.map((e) => e ?? undefined))?.status ?? 'completed'
    },
    reason: (s, _t, status) =>
      status === 'diverged'
        ? BROKEN_BASE
        : (membersEnd(s.ends.map((e) => e ?? undefined))?.reason ??
          `every problem is answered without a fit (${s.models.length})`),
    observe: (s) => ({ metrics: { problems: s.models.length } }),
  }
}

/** Whether a fitted base reports a decision function (so its scores are margins rather than probabilities). */
export const hasDecision = (f: Fitted): boolean => typeof f.decisionFunction === 'function'

/**
 * The confidence of a fitted binary base in the positive class, as scikit-learn's `_predict_binary`: its decision
 * function when it has one, else the probability of the second class, else its prediction.
 */
export function confidence(f: Fitted, x: TensorLike): Float64Array {
  if (f.decisionFunction !== undefined) return Float64Array.from(toFlat(f.decisionFunction(x)))
  if (f.predictProba !== undefined) {
    const p = f.predictProba(x)
    const k = p.shape[1] ?? 1
    const flat = toFlat(p)
    return Float64Array.from({ length: flat.length / k }, (_, i) => flat[i * k + (k - 1)] ?? 0)
  }
  return Float64Array.from(toFlat((f.predict as (x: TensorLike) => Tensor)(x)))
}

/** The labels a fitted base predicts for rows. */
export function predicted(f: Fitted, x: TensorLike): Float64Array {
  if (f.predict === undefined) return confidence(f, x)
  return Float64Array.from(toFlat(f.predict(x)))
}

/** A float64 tensor from row-major data and a shape. */
export const matrix = (data: ArrayLike<number>, shape: readonly number[]): Tensor =>
  fromStorage(Float64Array.from(data), [...shape], 'float64')
