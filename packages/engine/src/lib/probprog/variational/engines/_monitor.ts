/**
 * What the driver of a stochastic variational run watches about its own objective, shared by `svi` and `svi-natural`: a
 * short window of recent ELBO estimates (for the blow-up rule and the score of a start), an exponential moving average and the
 * checks of the stopping rule (`tol`, `patience`, `minSteps`, `window`), and block means of the whole run, which the
 * convergence criterion reads. The ELBO estimate of one step is noisy (one draw of the guide), so no rule reads a single
 * estimate: the stopping rule reads the moving average, the criterion a trend test on block means, and the blow-up rule the
 * median of the recent window. All state is numbers and two small tensors, so it serialises with the run.
 */

import { medianOf } from '../../../sampling/diagnostics/_draws.ts'
import {
  concat,
  fromStorage,
  item,
  mean,
  reshape,
  sliceAxis,
  square,
  sub,
  type Tensor,
  tensor,
  zeros,
} from '../../../tensor/index.ts'

/** How many recent estimates the blow-up rule and the score of a start look at. */
const RECENT = 31
/** How many block means are kept before neighbouring blocks are merged (the block size doubles). */
const BLOCKS = 64
/** The trend is significant when it exceeds this many standard errors ... */
const SLOPE_Z = 3
/** ... and this share of the objective's scale (a change smaller than this is not worth calling an unconverged fit). */
const SLOPE_REL = 2e-3

/** The rules a monitor applies (the window is the monitor's own). */
export interface MonitorRules {
  /** Stop when the relative change of the moving average between two checks stays below this (0: never). */
  readonly tol: number
  /** The number of checks in a row below `tol` that stop the run. */
  readonly patience: number
  /** No stop before this many estimates. */
  readonly minSteps: number
}

/** The state of a monitor. */
export interface Monitor {
  /** The window the monitor was started with (the time scale of its moving average, in steps). */
  readonly window: number
  /** Finite estimates seen. */
  readonly count: number
  /** The last up to 31 finite estimates, oldest first. */
  readonly recent: Tensor<'float64'>
  /** The moving average of the estimates with weight `1 / window` on a new one (started at the first estimate). */
  readonly fast: number
  /** The moving average at the last check of the stopping rule (NaN before the first). */
  readonly checked: number
  /** The checks in a row below `tol`. */
  readonly calm: number
  /** Means of consecutive blocks of `blockSize` estimates, oldest first. */
  readonly blocks: Tensor
  readonly blockSize: number
  readonly partialSum: number
  readonly partialCount: number
}

/** What looking at one estimate says. */
export interface Look {
  readonly monitor: Monitor
  /** The stopping rule has fired: the moving average has stayed within `tol` for `patience` checks. */
  readonly stop: boolean
}

const empty = (): Tensor<'float64'> => zeros([0])

/**
 * A monitor that has seen nothing.
 *
 * @param window - The time scale of its moving average in steps.
 * @returns The monitor.
 */
export function startMonitor(window: number): Monitor {
  return {
    window,
    count: 0,
    recent: empty(),
    fast: Number.NaN,
    checked: Number.NaN,
    calm: 0,
    blocks: empty(),
    blockSize: 1,
    partialSum: 0,
    partialCount: 0,
  }
}

/** The window with one more estimate at its end, cut to the last {@link RECENT}: one copy of the storage, no tensor operations. */
function pushRecent(recent: Tensor<'float64'>, elbo: number): Tensor<'float64'> {
  const old = recent.data
  const keep = Math.min(old.length, RECENT - 1)
  const next = new Float64Array(keep + 1)
  next.set(old.subarray(old.length - keep))
  next[keep] = elbo
  return fromStorage(next, [keep + 1], 'float64')
}

/**
 * The median of the recent estimates and a robust estimate of their spread (1.4826 times the median absolute deviation).
 *
 * @param m - The monitor.
 * @returns The centre and the spread, or `undefined` before ten estimates.
 */
export function recentCentre(m: Monitor): { readonly centre: number; readonly spread: number } | undefined {
  // The window is read from its storage (a float64 vector, never written) and the median is taken from a sorted copy.
  const recent = m.recent.data
  const n = recent.length
  if (n < 10) return undefined
  const centre = medianOf(recent)
  const deviations = new Float64Array(n)
  for (let i = 0; i < n; i++) deviations[i] = Math.abs((recent[i] ?? 0) - centre)
  return { centre, spread: 1.4826 * medianOf(deviations) }
}

/**
 * Whether an estimate is a blow-up: a fall below the median of the recent estimates by more than `factor` times the scale
 * of the objective there (the larger of its magnitude, its robust spread and one). A rise is never one. Needs ten recent
 * estimates; a run younger than that is judged by the non-finite and parameter-size rules only.
 *
 * @param m - The monitor.
 * @param elbo - The estimate.
 * @param factor - How many scales of a fall is a blow-up.
 * @returns Whether it is one.
 */
export function blowsUp(m: Monitor, elbo: number, factor: number): boolean {
  const recent = m.recent.data
  if (recent.length < 10) return false
  const centre = medianOf(recent)
  const fall = centre - elbo
  // The scale is at least the larger of the magnitude and one, so for a factor that is not negative a fall that is not
  // above that is no blow-up whatever the spread, and the spread (a second sort) is read only for a fall that is.
  if (factor >= 0 && !(fall > factor * Math.max(Math.abs(centre), 1))) return false
  const c = recentCentre(m)
  return c !== undefined && fall > factor * Math.max(Math.abs(c.centre), c.spread, 1)
}

/** The mean of the recent estimates (the last 31, or all of them before that): the run's ELBO at the end, or NaN before any estimate. */
export function recentMean(m: Monitor): number {
  return (m.recent.shape[0] ?? 0) === 0 ? Number.NaN : item(mean(m.recent))
}

/** The median of the recent estimates (a start's score at the end of its pilot), or NaN before any. */
export function recentMedian(m: Monitor): number {
  return m.recent.data.length === 0 ? Number.NaN : medianOf(m.recent.data)
}

/** The trend of the objective over the last blocks: how much the last quarter of them is above the quarter before, and its standard error. */
function trend(m: Monitor): { readonly rise: number; readonly se: number; readonly level: number } | undefined {
  const n = m.blocks.shape[0] ?? 0
  const L = Math.max(2, Math.floor(n / 4))
  if (n < 2 * L) return undefined
  const lastBlocks = sliceAxis(m.blocks, 0, n - 2 * L, n) as Tensor
  const a = item(mean(sliceAxis(lastBlocks, 0, L, 2 * L)))
  const b = item(mean(sliceAxis(lastBlocks, 0, 0, L)))
  // The noise of a block mean from the squared differences of neighbours, which a slow trend barely inflates.
  const steps = sub(sliceAxis(lastBlocks, 0, 1, 2 * L), sliceAxis(lastBlocks, 0, 0, 2 * L - 1))
  const variance = item(mean(square(steps))) / 2
  return { rise: a - b, se: Math.sqrt((variance * 2) / L), level: a }
}

/**
 * Whether the convergence criterion holds. It does when the run has had at least `4 window` estimates and the objective is not
 * still rising: the mean of the last quarter of the block means over the whole run so far is not above the mean of the quarter
 * before by more than 3 standard errors and more than 0.2 percent of the objective's size (a rise smaller than that is noise
 * or not worth the name). The comparison reads the whole run at a resolution that coarsens as it grows, so the start's
 * transient has left it once the run is a few times longer than the transient.
 *
 * @param m - The monitor.
 * @returns Whether it holds.
 */
export function isSettled(m: Monitor): boolean {
  if (m.count < 4 * m.window) return false
  const t = trend(m)
  if (t === undefined) return false
  const significant = t.rise > SLOPE_Z * t.se
  return !(significant && t.rise > SLOPE_REL * Math.max(1, Math.abs(t.level)))
}

/**
 * Take one finite ELBO estimate into the monitor and say whether the stopping rule has fired and the criterion holds.
 *
 * @param m - The monitor.
 * @param elbo - The estimate (finite).
 * @param rules - The rules.
 * @returns The new monitor and what it says.
 */
export function look(m: Monitor, elbo: number, rules: MonitorRules): Look {
  const count = m.count + 1
  const fast = Number.isNaN(m.fast) ? elbo : m.fast + (elbo - m.fast) / m.window
  const recent = pushRecent(m.recent, elbo)
  let { blocks, blockSize, partialSum, partialCount } = m
  partialSum += elbo
  partialCount += 1
  if (partialCount === blockSize) {
    blocks = concat([blocks, tensor([partialSum / blockSize])]) as Tensor
    partialSum = 0
    partialCount = 0
    if ((blocks.shape[0] ?? 0) >= BLOCKS) {
      blocks = mean(reshape(blocks, [(blocks.shape[0] ?? 0) / 2, 2]), 1) as Tensor
      blockSize *= 2
    }
  }
  let { checked, calm } = m
  if (rules.tol > 0 && count % m.window === 0) {
    if (!Number.isNaN(checked) && Math.abs(fast - checked) <= rules.tol * Math.max(1, Math.abs(fast))) calm += 1
    else calm = 0
    checked = fast
  }
  const next: Monitor = { ...m, count, recent, fast, checked, calm, blocks, blockSize, partialSum, partialCount }
  return { monitor: next, stop: rules.tol > 0 && calm >= rules.patience && count >= rules.minSteps }
}
