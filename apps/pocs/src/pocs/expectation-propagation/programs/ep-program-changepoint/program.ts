import { epSpecMethod, runAnytimeAsync } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { foldIn, key, poissonEach, split, uniform } from 'omai-engine/random'
import {
  add,
  arange,
  concat,
  cumsum,
  div,
  floor,
  less,
  mod,
  mul,
  sliceAxis,
  stack,
  sub,
  take,
  toArray,
  toFlat,
  where,
} from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import type { EpHooks } from '../../../../shared/ep/sweeps.ts'

export const RATES = [3, 9, 22] // the truth: the rate of each regime
export const PRIOR = { shape: [2, 2, 2], rate: [0.5, 1 / 6, 1 / 15] } // the model's: means 4, 12 and 30, each broad (a low, a middle and a high regime)

// region simulate
/**
 * A sticky chain over the regimes: stay with probability `stay`, else move to either other.
 * Poisson counts at each regime's rate.
 */
export function simulate(seed: number, stay = 0.95, steps = 80) {
  const [kz, ky] = split(key(seed), 2) as [ReturnType<typeof key>, ReturnType<typeof key>]
  const u = uniform(kz, [steps])
  // In [0, 1) when it moves.
  const move = div(sub(u, stay), 1 - stay)
  // A move goes one or two regimes on: the regime is a running sum of the shifts, mod 3.
  const shift = where(less(move, 0), 0, add(floor(mul(move, 2)), 1))
  const start = floor(mul(sliceAxis(u, 0, 0, 1), 3))
  const z = mod(cumsum(concat([start, sliceAxis(shift, 0, 1, steps)])), 3)
  // Each count has a key of its own.
  const y = poissonEach(take(RATES, z), (t) => foldIn(ky, t))
  return { z: toFlat(z), y: toFlat(y), stay }
}
// endregion

// region model
/**
 * z: a sticky Markov chain over three regimes.
 * Each regime has an unknown rate (gamma prior); the count at t is Poisson(rate[z_t]).
 */
export function model(stay: number) {
  return defineModel('poisson-changepoint', (b) => {
    const y = b.data('y', { dims: ['time'], support: 'count' })
    const regime = b.range('regime', { size: 3 })
    const move = (1 - stay) / 2
    const A = b.const(
      [
        [stay, move, move],
        [move, stay, move],
        [move, move, stay],
      ],
      ['from'],
    )
    const shape = b.const(PRIOR.shape, ['regime'])
    const rateScale = b.const(PRIOR.rate, ['regime'])
    // The unknown rate of each regime.
    const rate = b.latent('rate', d.gamma(shape, rateScale), { dims: [regime] })
    b.scan('z', {
      over: 'time',
      init: d.categorical({ probs: [1 / 3, 1 / 3, 1 / 3] }),
      step: ({ prev }) => d.categorical({ probs: ops.at(A, prev) }),
      emit: ({ state, observe }) => observe('y', d.poisson(ops.at(rate, state)), y),
    })
  })
}
// endregion

// region infer
/** Expectation propagation on the factor graph: the regime probabilities per step and the rates. */
export async function infer(y: readonly number[], stay: number, hooks: EpHooks = {}) {
  const bound = model(stay).bind({ y })
  const ep = epSpecMethod(bound)
  // No damped first sweeps: the regimes have different priors,
  // so there is no symmetric start to avoid.
  const tol = 1e-9
  const config = { tol, warmup: 'off' as const }
  const cap = 300
  const run = session(ep, { config, seed: 1, steps: cap, mode: 'live', logs: 'all' })
  // One sweep at a time: the page hears of each (the bar), and may stop the run.
  await runAnytimeAsync(run, {
    snapshot: { everySteps: 1 },
    onSnapshot: ({ t, state }) => hooks.onSweep?.({ sweep: t, cap, change: state.change, tol }),
    shouldStop: () => hooks.stopped?.() === true,
    yieldToPage: hooks.yieldToPage ?? (() => Promise.resolve()),
  })
  const post = ep.posterior?.(run.state, run.config)
  if (post === undefined) throw new Error('EP gave no posterior')
  // The probability of each regime at each step: one row per step.
  const steps = y.map((_, t) => post.marginal(`z[${t}]`).prob(arange(3)))
  const regimes = toArray(stack(steps)) as number[][]
  const rates = post.summary({ prob: 0.9 }).filter((r) => r.site === 'rate')
  return { bound, run, regimes, rates }
}
// endregion
