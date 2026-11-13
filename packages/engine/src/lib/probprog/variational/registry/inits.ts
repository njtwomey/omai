/**
 * The `inits` table: how the parameters of a guide start. `random` leaves them where the guide's own initialisers put them
 * (locations drawn from the run's key, scales small); `laplace` starts the guide at the Laplace approximation of the model;
 * `median`, `mean` and `prior` place the locations at the median or the mean of the model's prior at each site, or at a draw
 * from it (a start in the region the prior calls typical, in place of the uniform draw on (-2, 2) of the unconstrained scale).
 * A guide lists the starts that apply to it (`starts`), and a method that offers the `init` knob reads its choices from here.
 */

import { dict } from '../../../space/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import { initToMean, initToMedian, initToSample } from '../../density.ts'
import { type LaplaceInitGuide, laplaceInitialParams } from '../guides/guides-init.ts'
import { latentsVerdict } from './checks.ts'
import { defineInit, defineTable, type InitEntry, type Table } from './define.ts'

const choiceOf = (c: Config, name: string, fallback: string): string => {
  const v = c[name]
  return typeof v === 'string' ? v : fallback
}

const entries: readonly InitEntry[] = [
  defineInit({
    name: 'random',
    summary: "the guide's own initial parameters: locations drawn from the run's key, small scales",
    knobs: dict({}),
    check: latentsVerdict,
    start: () => undefined,
  }),
  defineInit({
    name: 'laplace',
    summary: 'the guide starts at the Laplace approximation of the model: the mode and the inverse Hessian there',
    knobs: dict({}),
    check: latentsVerdict,
    note: 'it fails or falls back to a fixed scale where the curvature is not positive definite (a funnel); on radon and stochastic volatility the start was worse than random in the audit (gap 9)',
    start: (program, guide, config) => {
      const rank = config['rank']
      const within = choiceOf(config, 'within', 'auto')
      return laplaceInitialParams(program, undefined, {
        guide: guide.name as LaplaceInitGuide,
        ...(typeof rank === 'number' && rank > 0 ? { rank } : {}),
        structured: {
          dependencies: choiceOf(config, 'dependencies', 'markov') as 'none' | 'parents' | 'markov' | 'full',
          ...(within === 'auto' ? {} : { within: within as 'diag' | 'full' }),
        },
      }).params as Record<string, Tensor>
    },
  }),
  defineInit({
    name: 'median',
    summary:
      "the guide's locations start at the median of the model's prior at each site (the scales at the initial scale)",
    knobs: dict({}),
    check: latentsVerdict,
    note: 'read by the automatic guides that take an initialisation strategy; a guide that does not starts as at random',
    start: () => undefined,
    strategy: () => initToMedian(),
  }),
  defineInit({
    name: 'mean',
    summary:
      "the guide's locations start at the mean of the model's prior at each site (the scales at the initial scale)",
    knobs: dict({}),
    check: latentsVerdict,
    note: 'a site whose prior has no mean falls back to the random start; a guide that takes no strategy starts as at random',
    start: () => undefined,
    strategy: () => initToMean(),
  }),
  defineInit({
    name: 'prior',
    summary:
      "the guide's locations start at a draw from the model's prior at each site (the scales at the initial scale)",
    knobs: dict({}),
    check: latentsVerdict,
    note: 'the draw is seeded by the run, so a seed gives a start; a guide that takes no strategy starts as at random',
    start: () => undefined,
    strategy: () => initToSample(),
  }),
]

/**
 * The initialisations by name: `random`, `laplace`, `median`, `mean` and `prior`. A method's `init` knob is a choice among
 * these; `laplace` applies to the guides that list it in their `starts`, the others to the automatic guides that take a strategy.
 *
 * @concept variational-inference
 * @index table The guide initialisations by name: random and Laplace.
 * @example
 * ```ts
 * import { guides, inits } from 'omai-engine/probprog/variational'
 * [inits.names, guides.get('autoNormal').starts, guides.get('autoFlowNormal').starts] // => [['random', 'laplace', 'median', 'mean', 'prior'], ['laplace'], []]
 * ```
 */
export const inits: Table<InitEntry> = defineTable('init', entries)
