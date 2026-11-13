/**
 * The `inits` table: how the parameters of a guide start. `random` leaves them where the guide's own initialisers put them
 * (locations drawn from the run's key, scales small); `laplace` starts the guide at the Laplace approximation of the model.
 * A guide lists the starts that apply to it (`starts`), and a method that offers the `init` knob reads its choices from here.
 */

import { dict } from '../../../space/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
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
]

/**
 * The initialisations by name: `random` and `laplace`. A method's `init` knob is a choice among these, restricted to the
 * ones the configured guide lists in its `starts`.
 *
 * @concept variational-inference
 * @index table The guide initialisations by name: random and Laplace.
 * @example
 * ```ts
 * import { guides, inits } from 'omai-engine/probprog/variational'
 * [inits.names, guides.get('autoNormal').starts, guides.get('autoFlowNormal').starts] // => [['random', 'laplace'], ['laplace'], []]
 * ```
 */
export const inits: Table<InitEntry> = defineTable('init', entries)
