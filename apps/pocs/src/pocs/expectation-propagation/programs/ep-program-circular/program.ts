import { epSpecMethod, runAnytimeAsync } from 'omai-engine/probprog/inference'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { foldIn, key, normal, uniform } from 'omai-engine/random'
import {
  add,
  arange,
  cast,
  cumsum,
  div,
  equal,
  flatten,
  floor,
  floorDiv,
  greaterEqual,
  lessEqual,
  mod,
  mul,
  ones,
  reshape,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import type { EpHooks } from '../../../../shared/ep/sweeps.ts'

/** One day, in hours. */
export const PERIOD = 24

/** The two generating densities of the post: a normal that straddles midnight, and a mixture of two. */
export const TRUTHS = {
  one: { weights: [1], means: [23], scales: [3] },
  two: { weights: [0.6, 0.4], means: [22, 9], scales: [2.5, 2] },
} as const
export type TruthName = keyof typeof TRUTHS

/** How the circle is handled: not at all, by shifting the means (the paper), by shifting the data (the post), or by extra rows (wrong). */
export type Variant = 'ignore' | 'means' | 'data' | 'rows'

// region simulate
/** Clock times in [0, 24): draws from the truth's mixture of normals, wrapped round the day. */
export function simulate(seed: number, truth: TruthName, draws: number): number[] {
  const { weights, means, scales } = TRUTHS[truth]
  const k = key(seed)
  const u = uniform(foldIn(k, 1), [draws])
  const e = normal(foldIn(k, 2), [draws])
  // Which component each draw comes from: the number of cumulative weights it has passed.
  const passed = lessEqual(reshape(cumsum(weights), [1, weights.length]), reshape(u, [draws, 1]))
  const c = cast(sum(passed, 1), 'int32')
  const x = add(take(tensor(means), c), mul(take(tensor(scales), c), e))
  // Wrapped round the day.
  const wrapped = sub(x, mul(PERIOD, floor(div(x, PERIOD))))
  return toFlat(where(greaterEqual(wrapped, PERIOD), 0, wrapped))
}
// endregion

// region model
/**
 * A mixture of `components` normals for clock times, one sd shared by all (a gamma precision).
 *
 * ignore: a plain Gaussian mixture, 23:50 and 00:10 are 23 h 40 apart.
 * means: the paper. Each reading may come from any of three copies of its component,
 *   a period early, on time or late (the mean is shifted), the central mean held
 *   inside [0, 24).
 * data: the post. The same, with the shift put on the reading instead of the mean.
 * rows: wrong. The three copies of every reading are three separate readings.
 */
export function model(variant: Variant, components: number) {
  return defineModel(`circular-${variant}`, (m) => {
    const row = m.range('row')
    const comp = m.range('comp', { size: components })
    // States 3k, 3k + 1, 3k + 2 of j are the early, on-time and late copy of component k.
    const state = m.range('state', { size: 3 * components })
    const compOf = m.data('compOf', { dims: [state] })
    const shiftOf = m.data('shiftOf', { dims: [state] })
    const hours = m.data('hours', { dims: [row] })
    // Where each component starts, spread evenly round the day.
    const start = m.data('start', { dims: [comp] })
    // Except for the plain mixture, the central mean is held inside one period.
    const dims = [comp]
    const constraint = { lower: 0, upper: PERIOD }
    const held = variant === 'ignore' ? { dims } : { dims, constraint }
    const mean = m.latent('mean', d.normal(start, 8), held)
    // The shared precision: sd 3 hours, broadly.
    const tau = m.latent('tau', d.gamma(2, 18))
    const sd = ops.div(1, ops.sqrt(tau))
    // The component of each reading, with Dirichlet weights (a single component needs neither).
    const first = m.data('first', { dims: [row] })
    const mix = components > 1 ? m.latent('weight', d.dirichlet(ones([components]))) : undefined
    const rowDims = { dims: [row] }
    const z = mix === undefined ? first : m.latent('z', d.categorical({ probs: mix }), rowDims)
    if (variant === 'ignore' || variant === 'rows') {
      m.observe('hours', d.normal(ops.at(mean, z), sd), hours)
      return
    }
    // The copy: given the component, the three copies are equally likely.
    const copies = m.const(rowsOfCopies(components), ['comp'])
    const probs = mix === undefined ? [1 / 3, 1 / 3, 1 / 3] : ops.at(copies, z)
    const j = m.latent('copy', d.categorical({ probs }), rowDims)
    if (variant === 'means') {
      const shifted = ops.add(ops.at(mean, compOf), shiftOf)
      m.observe('hours', d.normal(ops.at(shifted, j), sd), hours)
    } else {
      // The one normal stays; the reading is copied a period early and late,
      // and the copy picks which is scored.
      const copy = ops.sub(hours, ops.at(shiftOf, j))
      m.observe('hours', d.normal(ops.at(ops.at(mean, compOf), j), sd), copy)
    }
  })
}
// endregion

/** The probabilities of the three copies of each component: row k is 1/3 on states 3k..3k+2 and 0 elsewhere. */
const rowsOfCopies = (components: number): Value => {
  const owner = reshape(floorDiv(arange(3 * components), 3), [1, 3 * components])
  return where(equal(reshape(arange(components), [components, 1]), owner), 1 / 3, 0)
}

/** What the model reads: the clock times (tripled for the extra rows) and the tables of the copies. */
export function dataOf(variant: Variant, components: number, hours: readonly number[]) {
  const states = arange(3 * components)
  const readings = reshape(tensor(hours), [hours.length, 1])
  const copies = mul(arange(-1, 2), PERIOD)
  return {
    hours: variant === 'rows' ? flatten(add(readings, copies)) : tensor(hours),
    start: div(mul(add(arange(components), 0.5), PERIOD), components),
    compOf: floorDiv(states, 3),
    first: zeros([hours.length * (variant === 'rows' ? 3 : 1)]),
    shiftOf: mul(sub(mod(states, 3), 1), PERIOD),
  }
}

// region infer
type Hours = readonly number[]

/**
 * Expectation propagation on the factor graph: the means, the sd, the weights and
 * the copy of each reading.
 */
export async function infer(variant: Variant, count: number, hours: Hours, hooks: EpHooks = {}) {
  const bound = model(variant, count).bind(dataOf(variant, count, hours))
  const ep = epSpecMethod(bound)
  const tol = 1e-4
  const config = { tol, damping: 0.5 }
  const cap = 150
  const run = session(ep, { config, seed: 1, steps: cap, mode: 'live', logs: 'all' })
  // One sweep at a time: the page hears of each (the bar), and may stop the run.
  await runAnytimeAsync(run, {
    snapshot: { everySteps: 1 },
    onSnapshot: ({ t, state }) => hooks.onSweep?.({ sweep: t, cap, change: state.change, tol }),
    shouldStop: () => hooks.stopped?.() === true,
    yieldToPage: hooks.yieldToPage ?? (() => Promise.resolve()),
  })
  const posterior = ep.posterior?.(run.state, run.config)
  if (posterior === undefined) throw new Error('EP gave no posterior')
  return { bound, run, posterior }
}
// endregion
