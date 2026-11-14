/**
 * The knobs the variational methods share, read from the tables: the guide choice and the knobs of the guide families
 * (`guideKnobs`: the union of the knobs the automatic guides in the `guides` table own), the `init` choice (the `inits`
 * table), the knobs of the loop (`loopKnobs`: the stopping rule, the safeguards against divergence, gradient clipping, warm-up,
 * iterate averaging, restarts, the minibatch and the initial scale, every default today's behaviour) and the optimiser knobs
 * (the `optimisers` and `schedules` tables of `omai-engine/optim`, which are already tables, so nothing is copied). A method
 * composes these with the knobs of its estimator.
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

const initScale = real(1e-4, 10, {
  log: true,
  default: 0.1,
  label: 'initial scale',
  description: 'the scale the normal families start at (0.1 as NumPyro)',
})

/**
 * The knobs that decide which guide is built: the cache key of a guide in a method, and what its `init` reads. `guide`, then
 * the knobs of the automatic guides in the table.
 */
export const guideKnobNames: readonly string[] = ['guide', ...Object.keys(familyKnobs)]

/**
 * The knobs of the loop that the guide is also built from, beside its family: its initial scale, its start (an initialisation
 * strategy places its locations) and the minibatch (the guide is built from the program the minibatch is drawn from). A method
 * adds them to the cache key of its guides.
 */
export const guideBuildKnobNames: readonly string[] = ['initScale', 'init', 'subsample']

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
 * The knobs of the loop: the stopping rule (`patience`, `minSteps`, `window`, read with `tol`), the limits that end a run as
 * diverged (`maxParam`, `blowUp`), gradient clipping, warm-up, iterate averaging, restarts, the minibatch and the initial scale.
 * A knob left at its default leaves the run as it was.
 *
 * @concept variational-inference
 */
export const loopKnobs: Record<string, Space> = {
  patience: int(1, 1000, {
    default: 3,
    label: 'patience',
    description: 'quiet checks in a row that stop a run (read when the tolerance is above zero)',
  }),
  minSteps: int(0, 1_000_000, {
    default: 100,
    label: 'minimum steps',
    description: 'no stop by the tolerance before this many steps',
  }),
  window: int(2, 10_000, {
    default: 50,
    label: 'window',
    description:
      'the time scale in steps of the moving average the tolerance reads and the spacing of its checks; a run needs four windows before it can be called converged',
  }),
  maxParam: real(1, 1e12, {
    log: true,
    default: 1e6,
    label: 'largest parameter',
    description: 'a step that would take a parameter beyond this (unconstrained) ends the run diverged, rolled back',
  }),
  blowUp: real(1, 1e9, {
    log: true,
    default: 100,
    label: 'blow-up factor',
    description:
      'an ELBO estimate this many scales below the recent median ends the run diverged (the scale is the median, its spread or one, whichever is the largest)',
  }),
  clipNorm: real(0, 1e9, {
    default: 0,
    label: 'clip the gradient norm',
    description: 'clip the global norm of the gradient to this before the optimiser (0: off)',
  }),
  warmup: int(0, 1_000_000, {
    default: 0,
    label: 'warm-up steps',
    description: 'scale the updates up linearly over the first steps of a start (0: off)',
  }),
  average: int(0, 1_000_000, {
    default: 0,
    label: 'average over',
    description: 'report the running average of the parameters over about this many steps (0: the last iterate)',
  }),
  restarts: int(0, 64, {
    default: 0,
    label: 'restarts',
    description:
      'starts beyond the first: each runs a pilot from its own initial parameters and the best continues; the pilots count towards the steps',
  }),
  restartSteps: int(1, 1_000_000, {
    default: 100,
    label: 'pilot steps',
    description: 'steps of the pilot of each start',
  }),
  restartPerturbation: real(0, 10, {
    default: 0.5,
    label: 'restart perturbation',
    description:
      'noise added to a given starting point (a Laplace start) at each restart; random starts are independent draws',
  }),
  subsample: int(0, 100_000_000, {
    default: 0,
    label: 'minibatch',
    description:
      'draw this many of the elements of every larger plate at each step, scaling their log densities (0: the program as written); the plate bodies must read their data by the plate indices',
  }),
  initScale,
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
  learningRate: real(1e-5, 1, {
    log: true,
    default: 0.01,
    label: 'learning rate',
    description:
      'the step size, whatever the optimiser: the default of 0.01 suits Adam; plain SGD has no scale of its own, so the rate that suits one model is beyond twice the inverse curvature of another (0.01 is flagged diverged within a few steps on a Poisson regression and a small network, where 3e-4 converges on the first and 1e-3 or less is still short of the posterior on the second), and RMSprop, Adagrad and ADVI at a fixed rate are not tuned to the scale of the problem either; choose an adaptive optimiser, or set the rate from the curvature',
  }),
  tol: real(0, 1, {
    default: 0,
    label: 'tolerance',
    description:
      'stop when the moving average of the ELBO changes by less than this share between two checks, `patience` checks in a row (0: off)',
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
