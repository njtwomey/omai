/**
 * System norms, which measure a system's size as an operator: the H2 norm (output energy under white-noise input, from
 * a Gramian) and the H-infinity norm (the peak gain over all frequencies, by the Bruinsma-Steinbuch algorithm), as
 * python-control's `system_norm`.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { eigvals, solve, svdvals } from '../numerics/linalg/index.ts'
import {
  add,
  concat,
  eye,
  matmul,
  max,
  mul,
  primalOf,
  reshape,
  sqrt,
  sub,
  tensor,
  trace,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
  type TraceTarget,
  traceTarget,
} from '../trace/index.ts'
import { numbers } from './_shared.ts'
import { gram } from './analysis.ts'
import { freqresp } from './frequency.ts'
import { isDiscrete, type Lti, type StateSpace, toSs } from './representations.ts'
import { isStable, poles } from './stability.ts'

/**
 * The H2 norm (python-control norm with p = 2): sqrt(trace(C Wc C^T)) in continuous time (infinite unless D = 0),
 * sqrt(trace(C Wc C^T + D D^T)) in discrete time, infinite for an unstable system. Differentiable in the matrices.
 *
 * @param sys - The system.
 * @returns The norm (a scalar value).
 * @concept system-norms
 * @example
 * ```ts
 * import { h2Norm, tf } from 'omai-engine/systems'
 * import { item } from 'omai-engine/tensor'
 * item(h2Norm(tf([1], [1, 1]))) // => 0.7071067811865476
 * ```
 */
export function h2Norm(sys: Lti): Value {
  const s = toSs(sys)
  if (!isStable(s)) return tensor(Number.POSITIVE_INFINITY)
  if (!isDiscrete(s) && numbers(s.d).some((v) => v !== 0)) return tensor(Number.POSITIVE_INFINITY)
  const wc = gram(s, 'c')
  const ccT = trace(matmul(s.c, matmul(wc, transpose(s.c))))
  return sqrt(isDiscrete(s) ? add(ccT, trace(matmul(s.d, transpose(s.d)))) : ccT)
}

/** The H-infinity norm and where it peaks. */
export interface HinfNorm {
  /** The norm: the peak gain over frequency (a scalar value, differentiable in the system). */
  readonly norm: Value
  /** The frequency of the peak (radians per time unit; 0 for a peak at dc). */
  readonly frequency: number
}

/** sigma_max of the response at one frequency, as a value (the real embedding [[X, -Y], [Y, X]] for many channels). */
function peakGain(sys: StateSpace, w: number): Value {
  const h = freqresp(sys, [w]).h
  if (h.re.shape.length === 1) return reshape(sqrt(add(mul(h.re, h.re), mul(h.im, h.im))), [])
  const x = reshape(h.re, h.re.shape.slice(1) as number[])
  const y = reshape(h.im, h.im.shape.slice(1) as number[])
  return max(svdvals(concat([concat([x, mul(y, -1)], 1), concat([y, x], 1)], 0), { method: 'golub-kahan' }))
}

const gainAt = (sys: StateSpace, w: number): number => numbers(peakGain(sys, w)).at(0) ?? 0

/** Imaginary-axis eigenvalues (as frequencies) of the Hamiltonian of a continuous system at level gamma. */
function hamiltonianCrossings(s: StateSpace, gamma: number): number[] {
  const m = s.b.shape[1] ?? 0
  const p = s.c.shape[0] ?? 0
  const dT = transpose(s.d)
  const r = sub(mul(eye(m), gamma * gamma), matmul(dT, s.d))
  const sm = sub(mul(eye(p), gamma * gamma), matmul(s.d, dT))
  const rInvDtC = solve(r, matmul(dT, s.c))
  const ae = add(s.a, matmul(s.b, rInvDtC))
  const top = concat([ae, mul(matmul(s.b, solve(r, transpose(s.b))), gamma)], 1)
  const bottom = concat([mul(matmul(transpose(s.c), solve(sm, s.c)), -gamma), mul(transpose(ae), -1)], 1)
  const { re, im } = eigvals(primalOf(concat([top, bottom], 0)))
  const rv = numbers(re)
  const iv = numbers(im)
  const scale = Math.max(
    1,
    rv.reduce((acc, v, i) => Math.max(acc, Math.hypot(v, iv[i] ?? 0)), 0),
  )
  return iv.filter((w, i) => w >= 0 && Math.abs(rv[i] ?? 0) <= 1e-8 * scale).sort((a, b) => a - b)
}

/** A discrete system as the continuous system with the same H-infinity norm, through z = (1 + s) / (1 - s). */
function bilinearToContinuous(s: StateSpace): StateSpace {
  const n = s.a.shape[0] ?? 0
  const identity = eye(n)
  // A_c = (A + I)^{-1}(A - I), B_c = sqrt(2) (A + I)^{-1} B, C_c = sqrt(2) C (A + I)^{-1}, D_c = D - C (A + I)^{-1} B.
  const ap = add(s.a, identity)
  const a = solve(ap, sub(s.a, identity))
  const b = mul(solve(ap, s.b), Math.SQRT2)
  const cInv = transpose(solve(transpose(ap), transpose(s.c)))
  return { kind: 'ss', a, b, c: mul(cInv, Math.SQRT2), d: sub(s.d, matmul(cInv, s.b)), dt: 0 }
}

/** The most rounds of the peak search of {@link hinfNorm}. */
const HINF_ROUNDS = 100

/** The state of {@link hinfNormAlgorithm}: the largest gain found so far and where. */
export interface HinfNormState {
  /** The largest gain found: a lower bound on the norm (infinite for a system that is not stable). */
  readonly gamma: number
  /** The frequency of that gain (radians per time unit; not a number for a system that is not stable). */
  readonly frequency: number
  /** How much the last round raised the gain (absent before the first). */
  readonly change?: number
  /** The number of frequencies at which the gain crossed the level of the last round. */
  readonly crossings: number
  /** Whether there is nothing left to search. */
  readonly settled: boolean
}

/** What {@link hinfNormAlgorithm} writes. */
export interface HinfNormChannels {
  readonly gamma: RealSteps
  readonly change: RealSteps
  readonly frequency: RealSteps
  readonly crossings: RealSteps
}

/**
 * The channels of {@link hinfNormAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { hinfNormChannels } from 'omai-engine/systems'
 * Object.keys(hinfNormChannels) // => ['gamma', 'change', 'frequency', 'crossings']
 * ```
 */
export const hinfNormChannels: ChannelTable<HinfNormChannels> = {
  gamma: stepChannels.real('the largest gain found: a lower bound on the norm', 'higher'),
  change: stepChannels.real('how much the last round raised the gain'),
  frequency: stepChannels.real('the frequency of that gain (radians per time unit)'),
  crossings: stepChannels.real('the frequencies at which the gain crosses the level just above the best'),
}

const HINF_SCHEMA = channels({
  metrics: {
    gamma: {
      description: hinfNormChannels.gamma.description,
      direction: 'higher',
      quantity: 'objective',
    },
    change: { description: hinfNormChannels.change.description, quantity: 'change' },
    frequency: { description: hinfNormChannels.frequency.description },
    crossings: { description: hinfNormChannels.crossings.description },
  },
})

/**
 * The Bruinsma-Steinbuch peak search of {@link hinfNorm}, one step per level: the frequencies where the gain crosses a
 * level just above the best found (imaginary-axis eigenvalues of a Hamiltonian; discrete systems through the bilinear
 * map), and the gain between consecutive crossings. It ends `converged` when nothing exceeds the level.
 *
 * @param sys - The system.
 * @param options - Relative tolerance (default 1e-10).
 * @returns The search as an algorithm.
 * @concept system-norms
 * @example
 * ```ts
 * import { hinfNormAlgorithm, tf } from 'omai-engine/systems'
 * import { runAlgorithm } from 'omai-engine/trace'
 * runAlgorithm(hinfNormAlgorithm(tf([1], [1, 0.2, 1])), { maxSteps: 100 }).status // => 'converged'
 * ```
 */
export function hinfNormAlgorithm(
  sys: Lti,
  options: { readonly tol?: number } = {},
): Algorithm<HinfNormState, keyof HinfNormChannels> {
  const s = toSs(sys)
  const stable = isStable(s)
  const n = s.a.shape[0] ?? 0
  const tol = options.tol ?? 1e-10
  const discrete = isDiscrete(s)
  const c = stable && discrete && n > 0 ? bilinearToContinuous(s) : s
  // Map a continuous frequency of the transformed system back to the original's.
  const back = (w: number): number => (discrete ? (2 * Math.atan(w)) / s.dt : w)
  return {
    name: 'hinf-norm',
    config: { states: n, tol, discrete } as Json,
    schema: HINF_SCHEMA,
    init: () => {
      if (!stable) return { gamma: Number.POSITIVE_INFINITY, frequency: Number.NaN, crossings: 0, settled: true }
      const atInfinity = numbers(max(svdvals(c.d, { method: 'golub-kahan' }))).at(0) ?? 0
      if (n === 0) return { gamma: atInfinity, frequency: 0, crossings: 0, settled: true }
      // Initial lower bound: dc, infinity and the pole frequencies.
      const ps = poles(c)
      const candidates = [0, ...ps.re.map((re, i) => Math.hypot(re, ps.im[i] ?? 0)), ...ps.im.filter((v) => v > 0)]
      let best = 0
      let gamma = atInfinity
      for (const w of candidates) {
        const g = gainAt(c, w)
        if (g > gamma) {
          gamma = g
          best = w
        }
      }
      return { gamma, frequency: back(best), crossings: 0, settled: false }
    },
    step: (st) => {
      const crossings = hamiltonianCrossings(c, (1 + 2 * tol) * st.gamma)
      if (crossings.length === 0) return { ...st, change: 0, crossings: 0, settled: true }
      // The gain exceeds the level between consecutive crossings (from dc when their number is odd).
      const ws = crossings.length % 2 === 1 ? [0, ...crossings] : crossings
      let { gamma, frequency } = st
      let improved = false
      for (let k = 0; k + 1 < ws.length; k += 2) {
        const mid = ((ws[k] ?? 0) + (ws[k + 1] ?? 0)) / 2
        const g = gainAt(c, mid)
        if (g > gamma) {
          gamma = g
          frequency = back(mid)
          improved = true
        }
      }
      return { gamma, frequency, change: gamma - st.gamma, crossings: crossings.length, settled: !improved }
    },
    done: (st) => (st.settled ? (stable ? 'converged' : 'completed') : undefined),
    reason: (_s, _t, status) => {
      if (!stable) return 'the system is not stable: its norm is infinite'
      return status === 'converged' ? 'no gain exceeds the level just above the best found' : undefined
    },
    observe: (st): ObservationOf<HinfNormChannels> => {
      if (!Number.isFinite(st.gamma)) return { metrics: {} }
      const change = st.change === undefined ? {} : { change: st.change }
      return { metrics: { gamma: st.gamma, ...change, frequency: st.frequency, crossings: st.crossings } }
    },
  }
}

/**
 * The H-infinity norm of a stable system (python-control norm with p = 'inf'): the peak over frequency of the largest
 * singular value of the response, by the Bruinsma-Steinbuch two-step algorithm (Hamiltonian imaginary-axis eigenvalues
 * bracket the peaks; discrete systems through the bilinear map). The norm is evaluated at the peak as a value, so it is
 * differentiable in the system (the peak frequency is stationary). Infinite for an unstable system.
 *
 * @param sys - The system.
 * @param options - Relative tolerance (default 1e-10), and a tracer, policy or parent run for the search's tape.
 * @returns The norm and the peak frequency.
 * @concept system-norms
 * @example
 * ```ts
 * import { hinfNorm, tf } from 'omai-engine/systems'
 * import { item } from 'omai-engine/tensor'
 * Math.round(item(hinfNorm(tf([1], [1, 0.2, 1])).norm) * 1e8) / 1e8 // => 5.02518908
 * ```
 */
export function hinfNorm(sys: Lti, options: { readonly tol?: number } & TraceTarget = {}): HinfNorm {
  const s = toSs(sys)
  const search = hinfNormAlgorithm(s, options)
  const { state } = runAlgorithm(search, { ...traceTarget(options), maxSteps: HINF_ROUNDS })
  // Only a system that is not stable has no frequency at its peak.
  if (Number.isNaN(state.frequency)) return { norm: tensor(Number.POSITIVE_INFINITY), frequency: Number.NaN }
  if ((s.a.shape[0] ?? 0) === 0) return { norm: max(svdvals(s.d, { method: 'golub-kahan' })), frequency: 0 }
  return { norm: peakGain(s, state.frequency), frequency: state.frequency }
}

/**
 * A system norm (python-control system_norm): 2 for the H2 norm, 'inf' for the H-infinity norm.
 *
 * @param sys - The system.
 * @param p - 2 or 'inf'.
 * @returns The norm, a scalar value.
 * @throws OmaiError with code `value` for another p.
 * @concept system-norms
 * @example
 * ```ts
 * import { systemNorm, tf } from 'omai-engine/systems'
 * import { item } from 'omai-engine/tensor'
 * item(systemNorm(tf([2], [1, 1]), 'inf')) // => 2
 * ```
 */
export function systemNorm(sys: Lti, p: 2 | 'inf'): Value {
  if (p === 2) return h2Norm(sys)
  if (p === 'inf') return hinfNorm(sys).norm
  throw new OmaiError('value', `systemNorm: p must be 2 or 'inf', got ${String(p)}`)
}
