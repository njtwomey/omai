/**
 * The knobs the variational methods share, read from the tables: the guide choice and the knobs of the guide families
 * (`guideKnobs`: the union of the knobs the automatic guides in the `guides` table own), the `init` choice (the `inits`
 * table) and the optimiser knobs (the `optimisers` and `schedules` tables of `omai-engine/optim`, which are already tables,
 * so nothing is copied). A method composes these with the knobs of its estimator.
 */

import { optimisers, schedules } from '../../../optim/index.ts'
import { choice, int, real, type Space } from '../../../space/index.ts'
import { guides } from './guides.ts'
import { inits } from './inits.ts'

const familyKnobs: Record<string, Space> = {}
for (const g of guides.entries) {
  if (g.needs.length > 0) continue
  for (const [name, space] of Object.entries(g.knobs.spaces)) familyKnobs[name] ??= space
}

/**
 * The knobs that decide which guide is built: the cache key of a guide in a method, and what its `init` reads. `guide`, then
 * the knobs of the automatic guides in the table.
 */
export const guideKnobNames: readonly string[] = ['guide', ...Object.keys(familyKnobs)]

/**
 * The knobs of the guide choice: the family, and the knobs of the families that have any (the union over the automatic
 * guides of the `guides` table: `rank`, `numFlows`, `flow`, `dependencies`, `within`, `components`).
 *
 * @param names - The guides on offer, the first the default.
 * @returns The knob spaces by name.
 * @concept variational-inference
 */
export const guideKnobs = (names: readonly string[]): Record<string, Space> => ({
  guide: choice([...names], {
    default: names[0] ?? 'autoNormal',
    label: 'guide',
    description: 'the variational family',
  }),
  ...familyKnobs,
})

/**
 * The `init` knob, for the methods whose guide families can start at the Laplace approximation of the model: a choice among
 * the names of the `inits` table.
 *
 * @concept variational-inference
 */
export const initKnob: Record<string, Space> = {
  init: choice([...inits.names], {
    default: 'random',
    label: 'initialisation',
    description: 'random starting parameters, or the Laplace approximation of the model where the guide family allows',
  }),
}

/**
 * The knobs the variational methods share: the optimiser, the step-size schedule, the step size, the tolerance and the
 * gradient-variance estimates.
 *
 * @concept variational-inference
 */
export const optimiserKnobs: Record<string, Space> = {
  optimiser: { ...optimisers.space, default: 'adam' },
  schedule: { ...schedules.space, default: 'constant' },
  learningRate: real(1e-5, 1, { log: true, default: 0.01, label: 'learning rate' }),
  tol: real(0, 1, {
    default: 0,
    label: 'tolerance',
    description: 'stop when the smoothed ELBO settles by this much (0: off)',
  }),
  varianceEvery: int(0, 100_000, {
    default: 0,
    label: 'gradient variance every',
    description:
      'estimate the gradient variance every this many steps (0: never); it costs `varianceRepeats` extra estimates',
  }),
  varianceRepeats: int(2, 200, {
    default: 12,
    label: 'variance repeats',
    description: 'estimates per gradient-variance reading',
  }),
}
