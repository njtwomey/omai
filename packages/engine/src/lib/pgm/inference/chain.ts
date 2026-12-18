/**
 * Inference on chains, hidden Markov models and linear-chain CRFs: the forward-backward algorithm (filtered and
 * smoothed marginals, pairwise posteriors and the likelihood, scaled or in log space), forward filtering, Viterbi
 * decoding of the most probable path, the k best paths (list Viterbi), decoding under constraints on the moves,
 * posterior decoding and forward filtering backward sampling for exact path draws. Forward-backward and Viterbi also
 * come as algorithms that do one position of the chain per step, with the same numbers at the end.
 */

import { argmaxOf, logSumExpOf, maxOf, OmaiError } from '../../base/index.ts'
import { foldIn, type Key, uniform } from '../../random/index.ts'
import { ones, tensor, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  nullTracer,
  type ObservationOf,
  type RealSteps,
  type RunHandle,
  startRun,
  stepChannels,
  type TensorSteps,
  type TracePolicy,
  type Tracer,
} from '../../trace/index.ts'
import type { Rows } from '../_dense.ts'

/**
 * A chain-structured model in log space: the potentials of a hidden Markov model (log initial, transition and emission
 * probabilities) or of a linear-chain CRF (log potentials). The transition is one K x K matrix (homogeneous) or one per
 * step (T - 1 of them); entry [i][j] is the log potential of moving from state i to state j.
 *
 * @concept hidden-markov-models
 */
export interface ChainModel {
  readonly logInitial: readonly number[]
  readonly logTransition: Rows | readonly Rows[]
  /** The log emission (or unary) potential of each state at each step, `[T][K]`. */
  readonly logEmission: Rows
}

/** Options of the chain algorithms. */
export interface ChainOptions {
  /** `scaled` (Rabiner's normalised recursions in probability space, default) or `log` (log-sum-exp recursions). */
  readonly method?: 'scaled' | 'log'
  /** Where to send `forward` and `backward` message events (one per step). */
  readonly tracer?: Tracer
  readonly policy?: TracePolicy
}

/** Result of {@link forwardBackward}. */
export interface ForwardBackwardResult {
  /** log of the total over all paths: log p(x) for an HMM, log Z for a CRF. */
  readonly logLikelihood: number
  /** Posterior marginals p(z_t | x), `[T][K]`. */
  readonly posteriors: number[][]
  /** Pairwise posteriors p(z_t = i, z_{t+1} = j | x), `[T - 1][K][K]`. */
  readonly pairwise: number[][][]
  /** Filtered marginals p(z_t | x_{1..t}) (the normalised forward messages), `[T][K]`. */
  readonly forward: number[][]
  /** Backward messages, scaled so that forward * backward is the posterior, `[T][K]`. */
  readonly backward: number[][]
}

/** The result of {@link forwardBackward} called with `pairwise: false`: everything but the pairwise posteriors. */
export type ForwardBackwardMarginals = Omit<ForwardBackwardResult, 'pairwise'>

interface Checked {
  readonly T: number
  readonly K: number
  readonly transitionAt: (t: number) => Rows
}

function check(chain: ChainModel, name: string): Checked {
  const K = chain.logInitial.length
  const T = chain.logEmission.length
  if (K === 0) throw new OmaiError('value', `${name}: no states`)
  for (const row of chain.logEmission)
    if (row.length !== K) throw new OmaiError('shape', `${name}: every emission row needs ${K} entries`)
  const tr = chain.logTransition
  const perStep = Array.isArray(tr[0]?.[0])
  const mats = (perStep ? tr : [tr]) as readonly Rows[]
  for (const m of mats) {
    if (m.length !== K || m.some((r) => r.length !== K))
      throw new OmaiError('shape', `${name}: transitions must be ${K} x ${K}`)
  }
  if (perStep && mats.length < T - 1) throw new OmaiError('shape', `${name}: ${T - 1} transition matrices needed`)
  return { T, K, transitionAt: (t) => (perStep ? (mats[t] ?? []) : (mats[0] ?? [])) }
}

function trace(options: ChainOptions, name: string, config: Record<string, number | string>): RunHandle {
  return startRun(options.tracer ?? nullTracer, {
    name,
    seed: null,
    config,
    ...(options.policy === undefined ? {} : { policy: options.policy }),
  })
}

/** exp of a log vector shifted by its maximum; returns the values and the shift. */
function shifted(logs: readonly number[]): { values: number[]; shift: number } {
  const m = maxOf(logs)
  if (m === Number.NEGATIVE_INFINITY) throw new OmaiError('value', 'chain: a step has zero potential for every state')
  return { values: logs.map((l) => Math.exp(l - m)), shift: m }
}

function normaliseRow(v: number[]): number {
  let s = 0
  for (const x of v) s += x
  if (!(s > 0)) throw new OmaiError('value', 'chain: the observations have zero probability')
  for (let i = 0; i < v.length; i++) v[i] = (v[i] ?? 0) / s
  return s
}

/**
 * The forward-backward algorithm on a chain: filtered marginals, smoothed posteriors, pairwise posteriors and the log
 * likelihood, either with Rabiner's scaled recursions or in log space (the two agree to rounding). Emits one `forward`
 * and one `backward` message per step. The pairwise posteriors are a `[T - 1][K][K]` array that most callers never
 * read: pass `pairwise: false` (see the second signature) and they are not built.
 *
 * @param chain - The chain potentials.
 * @param options - Method and tracer (`pairwise: true`, the default, is the only value that keeps the pairwise array).
 * @returns Log-likelihood, posteriors, pairwise posteriors and the forward and backward messages.
 * @throws OmaiError with code `value` when the observations are impossible.
 * @concept forward-backward
 * @index function Forward-backward smoothing on chains; viterbi finds the best path.
 * @example
 * ```ts
 * import { forwardBackward } from 'omai-engine/pgm'
 * const chain = {
 *   logInitial: [Math.log(0.5), Math.log(0.5)],
 *   logTransition: [[Math.log(0.9), Math.log(0.1)], [Math.log(0.1), Math.log(0.9)]],
 *   logEmission: [[Math.log(0.8), Math.log(0.2)], [Math.log(0.8), Math.log(0.2)]],
 * }
 * forwardBackward(chain).posteriors[1]?.map((p) => Math.round(p * 1000) / 1000) // => [0.919, 0.081]
 * 'pairwise' in forwardBackward(chain, { pairwise: false }) // => false
 * ```
 */
export function forwardBackward(
  chain: ChainModel,
  options?: ChainOptions & { readonly pairwise?: true },
): ForwardBackwardResult
/**
 * The forward-backward algorithm without the pairwise posteriors: the same posteriors, forward and backward messages
 * and likelihood, with no `[T - 1][K][K]` array (the scaled recursions take about half the time, the log ones about a
 * third, and a long chain needs T K^2 fewer numbers of memory).
 *
 * @param chain - The chain potentials.
 * @param options - `pairwise: false`, the method and the tracer.
 * @returns Log-likelihood, posteriors and the forward and backward messages.
 * @throws OmaiError with code `value` when the observations are impossible.
 */
export function forwardBackward(
  chain: ChainModel,
  options: ChainOptions & { readonly pairwise: false },
): ForwardBackwardMarginals
export function forwardBackward(
  chain: ChainModel,
  options: ChainOptions & { readonly pairwise?: boolean } = {},
): ForwardBackwardResult | ForwardBackwardMarginals {
  const { T, K, transitionAt } = check(chain, 'forwardBackward')
  const method = options.method ?? 'scaled'
  const withPairwise = options.pairwise !== false
  const run = trace(options, 'forwardBackward', { method, T, K })
  if (T === 0) {
    run.end('completed', 0, {})
    return withPairwise
      ? { logLikelihood: 0, posteriors: [], pairwise: [], forward: [], backward: [] }
      : { logLikelihood: 0, posteriors: [], forward: [], backward: [] }
  }
  const result =
    method === 'log'
      ? logRecursions(chain, T, K, transitionAt, withPairwise)
      : scaledRecursions(chain, T, K, transitionAt, withPairwise)
  for (let t = 0; t < T; t++) run.message(t, 'forward', { t, values: result.forward[t] ?? [] }, { to: `z${t}` })
  for (let t = T - 1; t >= 0; t--)
    run.message(T - 1 - t, 'backward', { t, values: result.backward[t] ?? [] }, { to: `z${t}` })
  run.end('completed', T, { logLikelihood: result.logLikelihood })
  return result
}

/** The last forward message through the exponentiated transition, before the data and the normalisation. */
function advanced(prev: readonly number[], A: readonly number[][] | undefined, K: number): number[] {
  const a = new Array<number>(K)
  for (let j = 0; j < K; j++) {
    let s = 0
    for (let i = 0; i < K; i++) s += (prev[i] ?? 0) * (A?.[i]?.[j] ?? 0)
    a[j] = s
  }
  return a
}

/** The scaled backward message of a position from the next one: its transition, emissions and scale. */
function receded(
  next: readonly number[],
  A: readonly number[][] | undefined,
  emission: readonly number[] | undefined,
  scale: number,
  K: number,
): number[] {
  const b = new Array<number>(K)
  for (let i = 0; i < K; i++) {
    let s = 0
    for (let j = 0; j < K; j++) s += (A?.[i]?.[j] ?? 0) * (emission?.[j] ?? 0) * (next[j] ?? 0)
    b[i] = s / scale
  }
  return b
}

/** One step of max-product: the best log score into each state and the state it comes from (the lower one on a tie). */
function bestInto(
  score: readonly number[],
  A: Rows,
  emission: readonly number[] | undefined,
  K: number,
): { readonly next: number[]; readonly pointer: number[] } {
  const pointer: number[] = new Array(K)
  const next = new Array<number>(K)
  for (let j = 0; j < K; j++) {
    // the first of the largest candidates, as argmaxOf
    let best = 0
    let top = (score[0] ?? Number.NEGATIVE_INFINITY) + (A[0]?.[j] ?? 0)
    for (let i = 1; i < K; i++) {
      const cand = (score[i] ?? Number.NEGATIVE_INFINITY) + (A[i]?.[j] ?? 0)
      if (cand > top) {
        best = i
        top = cand
      }
    }
    pointer[j] = best
    next[j] = top + (emission?.[j] ?? 0)
  }
  return { next, pointer }
}

/** A transition matrix exponentiated after its largest entry is taken out. */
function exponentiatedTransition(m: Rows): { values: number[][]; shift: number } {
  const shift = maxOf(m.flat())
  return { values: m.map((r) => r.map((l) => Math.exp(l - shift))), shift }
}

/** The scaled forward pass: the normalised forward messages, the scales and the exponentiated potentials it used. */
interface ScaledForward {
  readonly forward: number[][]
  /** The one-step predictions p(z_t | x_{1..t-1}), when asked for. */
  readonly predicted: number[][]
  readonly scales: number[]
  readonly logL: number
  readonly trans: readonly { readonly values: number[][]; readonly shift: number }[]
  readonly emission: readonly { readonly values: number[]; readonly shift: number }[]
}

function scaledForward(
  chain: ChainModel,
  T: number,
  K: number,
  transitionAt: (t: number) => Rows,
  withPredicted: boolean,
): ScaledForward {
  const emission = chain.logEmission.map((r) => shifted(r))
  const init = shifted(chain.logInitial)
  // a homogeneous chain shares one matrix: exponentiate each distinct matrix once
  const exponentiated = new Map<Rows, { values: number[][]; shift: number }>()
  const trans = Array.from({ length: Math.max(T - 1, 0) }, (_, t) => {
    const m = transitionAt(t)
    let e = exponentiated.get(m)
    if (e === undefined) {
      e = exponentiatedTransition(m)
      exponentiated.set(m, e)
    }
    return e
  })
  const forward: number[][] = []
  const predicted: number[][] = []
  const scales: number[] = []
  let logL = init.shift
  if (withPredicted) {
    const p0 = [...init.values]
    normaliseRow(p0)
    predicted.push(p0)
  }
  const a0 = init.values.map((p, k) => p * (emission[0]?.values[k] ?? 0))
  scales.push(normaliseRow(a0))
  logL += Math.log(scales[0] ?? 1) + (emission[0]?.shift ?? 0)
  forward.push(a0)
  for (let t = 1; t < T; t++) {
    const prev = forward[t - 1] ?? []
    const A = trans[t - 1]
    const e = emission[t]
    const a = advanced(prev, A?.values, K)
    if (withPredicted) {
      const p = [...a]
      normaliseRow(p)
      predicted.push(p)
    }
    for (let j = 0; j < K; j++) a[j] = (a[j] ?? 0) * (e?.values[j] ?? 0)
    const c = normaliseRow(a)
    scales.push(c)
    logL += Math.log(c) + (e?.shift ?? 0) + (A?.shift ?? 0)
    forward.push(a)
  }
  return { forward, predicted, scales, logL, trans, emission }
}

function scaledRecursions(
  chain: ChainModel,
  T: number,
  K: number,
  transitionAt: (t: number) => Rows,
  withPairwise: boolean,
): ForwardBackwardResult | ForwardBackwardMarginals {
  const { forward, scales, logL, trans, emission } = scaledForward(chain, T, K, transitionAt, false)
  const backward: number[][] = new Array(T)
  backward[T - 1] = new Array<number>(K).fill(1)
  for (let t = T - 2; t >= 0; t--) {
    const next = backward[t + 1] ?? []
    const A = trans[t]
    const e = emission[t + 1]
    const c = scales[t + 1] ?? 1
    backward[t] = receded(next, A?.values, e?.values, c, K)
  }
  const posteriors = forward.map((a, t) => a.map((v, k) => v * (backward[t]?.[k] ?? 0)))
  if (!withPairwise) return { logLikelihood: logL, posteriors, forward, backward }
  const pairwise: number[][][] = new Array(Math.max(T - 1, 0))
  for (let t = 0; t < T - 1; t++) {
    const A = trans[t]
    const e = emission[t + 1]
    const c = scales[t + 1] ?? 1
    const f = forward[t] ?? []
    const nb = backward[t + 1] ?? []
    const rows: number[][] = new Array(K)
    for (let i = 0; i < K; i++) {
      const row = new Array<number>(K)
      for (let j = 0; j < K; j++)
        row[j] = ((f[i] ?? 0) * (A?.values[i]?.[j] ?? 0) * (e?.values[j] ?? 0) * (nb[j] ?? 0)) / c
      rows[i] = row
    }
    pairwise[t] = rows
  }
  return { logLikelihood: logL, posteriors, pairwise, forward, backward }
}

function logRecursions(
  chain: ChainModel,
  T: number,
  K: number,
  transitionAt: (t: number) => Rows,
  withPairwise: boolean,
): ForwardBackwardResult | ForwardBackwardMarginals {
  const E = chain.logEmission
  // one scratch row for the candidates of a log-sum-exp, so a cell allocates nothing
  const cand = new Array<number>(K)
  const logAlpha: number[][] = [chain.logInitial.map((l, k) => l + (E[0]?.[k] ?? 0))]
  for (let t = 1; t < T; t++) {
    const A = transitionAt(t - 1)
    const prev = logAlpha[t - 1] ?? []
    const next = new Array<number>(K)
    for (let j = 0; j < K; j++) {
      for (let i = 0; i < K; i++) cand[i] = (prev[i] ?? 0) + (A[i]?.[j] ?? 0)
      next[j] = logSumExpOf(cand) + (E[t]?.[j] ?? 0)
    }
    logAlpha.push(next)
  }
  const logBeta: number[][] = new Array(T)
  logBeta[T - 1] = new Array<number>(K).fill(0)
  for (let t = T - 2; t >= 0; t--) {
    const A = transitionAt(t)
    const next = logBeta[t + 1] ?? []
    const b = new Array<number>(K)
    for (let i = 0; i < K; i++) {
      for (let j = 0; j < K; j++) cand[j] = (A[i]?.[j] ?? 0) + (E[t + 1]?.[j] ?? 0) + (next[j] ?? 0)
      b[i] = logSumExpOf(cand)
    }
    logBeta[t] = b
  }
  const logL = logSumExpOf(logAlpha[T - 1] ?? [])
  if (logL === Number.NEGATIVE_INFINITY) throw new OmaiError('value', 'chain: the observations have zero probability')
  const forward = logAlpha.map((a) => {
    const z = logSumExpOf(a)
    return a.map((v) => Math.exp(v - z))
  })
  // Scale the backward messages so that forward * backward is the posterior.
  const backward = logBeta.map((b, t) => {
    const z = logSumExpOf(logAlpha[t] ?? [])
    return b.map((v) => Math.exp(v + z - logL))
  })
  const posteriors = logAlpha.map((a, t) => a.map((v, k) => Math.exp(v + (logBeta[t]?.[k] ?? 0) - logL)))
  if (!withPairwise) return { logLikelihood: logL, posteriors, forward, backward }
  const pairwise = Array.from({ length: Math.max(T - 1, 0) }, (_, t) => {
    const A = transitionAt(t)
    return Array.from({ length: K }, (_, i) =>
      Array.from({ length: K }, (_, j) =>
        Math.exp((logAlpha[t]?.[i] ?? 0) + (A[i]?.[j] ?? 0) + (E[t + 1]?.[j] ?? 0) + (logBeta[t + 1]?.[j] ?? 0) - logL),
      ),
    )
  })
  return { logLikelihood: logL, posteriors, pairwise, forward, backward }
}

/**
 * Forward filtering: the filtered marginals p(z_t | x_{1..t}), the one-step predictions p(z_t | x_{1..t-1}) and the log
 * likelihood, in one pass. The default `scaled` method is Rabiner's normalised recursion in probability space (the
 * forward half of {@link forwardBackward}'s, a K x K product a step); `log` works in log space, which survives
 * transition potentials that span hundreds of nats (some linear-chain CRFs), at about four times the cost.
 *
 * @param chain - The chain potentials.
 * @param options - `method` (`scaled` by default or `log`) and the tracer (one `forward` message per step).
 * @returns Filtered and predicted marginals and the log-likelihood.
 * @throws OmaiError with code `value` when the observations are impossible.
 * @concept forward-backward
 * @example
 * ```ts
 * import { forwardFilter } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0].map(() => Math.log(0.5)), logTransition: [[0, -Infinity], [-Infinity, 0]], logEmission: [[Math.log(0.9), Math.log(0.1)]] }
 * forwardFilter(chain).filtered[0]?.map((p) => Math.round(p * 10) / 10) // => [0.9, 0.1]
 * forwardFilter(chain, { method: 'log' }).filtered[0]?.map((p) => Math.round(p * 10) / 10) // => [0.9, 0.1]
 * ```
 */
export function forwardFilter(
  chain: ChainModel,
  options: ChainOptions = {},
): { readonly filtered: number[][]; readonly predicted: number[][]; readonly logLikelihood: number } {
  const { T, K, transitionAt } = check(chain, 'forwardFilter')
  const run = trace(options, 'forwardFilter', { T, K })
  if (options.method === 'log') return logFilter(chain, T, K, transitionAt, run)
  if (T === 0) {
    run.end('completed', 0, { logLikelihood: 0 })
    return { filtered: [], predicted: [], logLikelihood: 0 }
  }
  const { forward, predicted, logL } = scaledForward(chain, T, K, transitionAt, true)
  for (let t = 0; t < T; t++) run.message(t, 'forward', { t, values: forward[t] ?? [] }, { to: `z${t}` })
  run.end('completed', T, { logLikelihood: logL })
  return { filtered: forward, predicted, logLikelihood: logL }
}

function logFilter(
  chain: ChainModel,
  T: number,
  K: number,
  transitionAt: (t: number) => Rows,
  run: RunHandle,
): { readonly filtered: number[][]; readonly predicted: number[][]; readonly logLikelihood: number } {
  const filtered: number[][] = []
  const predicted: number[][] = []
  const cand = new Array<number>(K)
  let logL = 0
  for (let t = 0; t < T; t++) {
    let logPrior: number[]
    if (t === 0) {
      const z = logSumExpOf(chain.logInitial)
      logPrior = chain.logInitial.map((l) => l - z)
      logL += z
    } else {
      const A = transitionAt(t - 1)
      // the K logarithms of the previous step once, not one per cell
      const logPrev = (filtered[t - 1] ?? []).map(Math.log)
      const raw = new Array<number>(K)
      for (let j = 0; j < K; j++) {
        for (let i = 0; i < K; i++) cand[i] = (logPrev[i] ?? 0) + (A[i]?.[j] ?? 0)
        raw[j] = logSumExpOf(cand)
      }
      const z = logSumExpOf(raw)
      logPrior = raw.map((l) => l - z)
      logL += z
    }
    predicted.push(logPrior.map(Math.exp))
    const post = logPrior.map((l, k) => l + (chain.logEmission[t]?.[k] ?? 0))
    const z = logSumExpOf(post)
    if (z === Number.NEGATIVE_INFINITY) throw new OmaiError('value', 'chain: the observations have zero probability')
    logL += z
    filtered.push(post.map((l) => Math.exp(l - z)))
    run.message(t, 'forward', { t, values: filtered[t] ?? [] }, { to: `z${t}` })
  }
  run.end('completed', T, { logLikelihood: logL })
  return { filtered, predicted, logLikelihood: logL }
}

/**
 * The Viterbi algorithm: the single most probable state path (max-product on the chain, with back-pointers; ties go
 * to the lower state).
 *
 * @param chain - The chain potentials.
 * @param options - Tracer (one `viterbi` message per step, the best log score of each state).
 * @returns The path and its log potential (log p(x, z) for an HMM).
 * @concept viterbi
 * @example
 * ```ts
 * import { viterbi } from 'omai-engine/pgm'
 * const chain = {
 *   logInitial: [Math.log(0.6), Math.log(0.4)],
 *   logTransition: [[Math.log(0.7), Math.log(0.3)], [Math.log(0.4), Math.log(0.6)]],
 *   logEmission: [[Math.log(0.1), Math.log(0.6)], [Math.log(0.4), Math.log(0.3)], [Math.log(0.5), Math.log(0.1)]],
 * }
 * viterbi(chain).path // => [1, 0, 0]
 * ```
 */
export function viterbi(
  chain: ChainModel,
  options: Omit<ChainOptions, 'method'> = {},
): { readonly path: number[]; readonly logProbability: number } {
  const { T, K, transitionAt } = check(chain, 'viterbi')
  const run = trace(options, 'viterbi', { T, K })
  if (T === 0) {
    run.end('completed', 0, {})
    return { path: [], logProbability: 0 }
  }
  let score = chain.logInitial.map((l, k) => l + (chain.logEmission[0]?.[k] ?? 0))
  run.message(0, 'viterbi', { t: 0, values: score }, { to: 'z0' })
  const back: number[][] = []
  for (let t = 1; t < T; t++) {
    const { next, pointer } = bestInto(score, transitionAt(t - 1), chain.logEmission[t], K)
    back.push(pointer)
    score = next
    run.message(t, 'viterbi', { t, values: score }, { to: `z${t}` })
  }
  const last = argmaxOf(score)
  const logProbability = score[last] ?? Number.NEGATIVE_INFINITY
  if (logProbability === Number.NEGATIVE_INFINITY)
    throw new OmaiError('value', 'viterbi: every path has zero probability')
  const path = new Array<number>(T)
  path[T - 1] = last
  for (let t = T - 2; t >= 0; t--) path[t] = back[t]?.[path[t + 1] ?? 0] ?? 0
  run.end('completed', T, { logProbability })
  return { path, logProbability }
}

/** One partial path of the list Viterbi recursion: its score and where it came from. */
interface Partial {
  readonly score: number
  readonly from: number
  readonly rank: number
}

/**
 * List Viterbi (the k best paths, Seshadri and Sundberg 1994): the k highest-scoring state paths in decreasing order of
 * score, exactly, keeping the k best partial paths into every state at every step. The first is the Viterbi path (ties
 * go to the lower state, as {@link viterbi}); fewer than k are returned when fewer paths have positive potential.
 *
 * @param chain - The chain potentials.
 * @param k - How many paths to return (a positive integer).
 * @returns The paths with their log potentials, best first (empty when every path has zero potential).
 * @throws OmaiError with code `value` for k below 1.
 * @concept viterbi
 * @index function List Viterbi: the k best state paths of a chain, exactly.
 * @example
 * ```ts
 * import { viterbiKBest } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0], logTransition: [[0, 0], [0, 0]], logEmission: [[Math.log(3), 0], [0, Math.log(2)]] }
 * viterbiKBest(chain, 3).map((r) => r.path) // => [[0, 1], [0, 0], [1, 1]]
 * ```
 */
export function viterbiKBest(
  chain: ChainModel,
  k: number,
): { readonly path: number[]; readonly logProbability: number }[] {
  const { T, K, transitionAt } = check(chain, 'viterbiKBest')
  if (!Number.isInteger(k) || k < 1) throw new OmaiError('value', 'viterbiKBest: k must be a positive integer')
  if (T === 0) return [{ path: [], logProbability: 0 }]
  const byScore = (a: Partial, b: Partial): number => b.score - a.score
  // lists[t][j]: the best partial paths ending in state j at step t, best first
  const lists: Partial[][][] = [
    Array.from({ length: K }, (_, j) => {
      const score = (chain.logInitial[j] ?? Number.NEGATIVE_INFINITY) + (chain.logEmission[0]?.[j] ?? 0)
      return score > Number.NEGATIVE_INFINITY ? [{ score, from: -1, rank: 0 }] : []
    }),
  ]
  for (let t = 1; t < T; t++) {
    const A = transitionAt(t - 1)
    const prev = lists[t - 1] ?? []
    const next: Partial[][] = []
    for (let j = 0; j < K; j++) {
      const candidates: Partial[] = []
      for (let i = 0; i < K; i++)
        for (const [rank, p] of (prev[i] ?? []).entries()) {
          const score = p.score + (A[i]?.[j] ?? 0) + (chain.logEmission[t]?.[j] ?? 0)
          if (score > Number.NEGATIVE_INFINITY) candidates.push({ score, from: i, rank })
        }
      // a stable sort keeps the lower state (then the better rank) first among equal scores
      next.push(candidates.sort(byScore).slice(0, k))
    }
    lists.push(next)
  }
  const finals: (Partial & { readonly state: number })[] = []
  for (const [state, list] of (lists[T - 1] ?? []).entries())
    for (const [rank, p] of list.entries()) finals.push({ ...p, from: state, rank, state })
  finals.sort(byScore)
  return finals.slice(0, k).map((f) => {
    const path = new Array<number>(T)
    let state = f.state
    let rank = f.rank
    for (let t = T - 1; t >= 0; t--) {
      path[t] = state
      const p = lists[t]?.[state]?.[rank]
      state = p?.from ?? 0
      rank = p?.rank ?? 0
    }
    return { path, logProbability: f.score }
  })
}

/**
 * Constraints on the paths of a chain: which moves are allowed. Every part is optional, and a path is feasible when it
 * satisfies all of them. Labels are state indices.
 */
export interface ChainConstraints {
  /** The allowed moves, `[K][K]`: `transitions[i][j]` is true when state i may be followed by state j. */
  readonly transitions?: readonly (readonly boolean[])[]
  /** The states a path may start in, one flag per state. */
  readonly start?: readonly boolean[]
  /** The states a path may end in, one flag per state. */
  readonly end?: readonly boolean[]
  /** For each position, the states allowed there (`undefined` for all of them); positions beyond the list are free. */
  readonly positions?: readonly (readonly number[] | undefined)[]
}

/**
 * The chain with the forbidden moves of the constraints removed (their log potential set to minus infinity): every
 * path of the result is a feasible path of the original with the same potential, and the normalised distribution over
 * its paths is the original one conditioned on feasibility. Viterbi, forward-backward and sampling on it are then
 * constrained decoding, constrained marginals and constrained sampling.
 *
 * @param chain - The chain potentials.
 * @param constraints - The allowed moves.
 * @returns The constrained chain.
 * @throws OmaiError with code `shape` for masks of the wrong size.
 * @concept viterbi
 * @example
 * ```ts
 * import { constrainChain } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0], logTransition: [[0, 0], [0, 0]], logEmission: [[0, 0], [0, 0]] }
 * constrainChain(chain, { transitions: [[true, false], [true, true]] }).logTransition // => [[0, -Infinity], [0, 0]]
 * ```
 */
export function constrainChain(chain: ChainModel, constraints: ChainConstraints): ChainModel {
  const { T, K } = check(chain, 'constrainChain')
  const { transitions, start, end, positions } = constraints
  if (transitions !== undefined && (transitions.length !== K || transitions.some((r) => r.length !== K)))
    throw new OmaiError('shape', `constrainChain: transitions must be ${K} x ${K}`)
  for (const mask of [start, end])
    if (mask !== undefined && mask.length !== K)
      throw new OmaiError('shape', `constrainChain: start and end need ${K} flags`)
  const forbid = (mat: Rows): Rows =>
    transitions === undefined
      ? mat
      : mat.map((row, i) => row.map((v, j) => (transitions[i]?.[j] === true ? v : Number.NEGATIVE_INFINITY)))
  const logTransition = Array.isArray(chain.logTransition[0]?.[0])
    ? (chain.logTransition as readonly Rows[]).map(forbid)
    : forbid(chain.logTransition as Rows)
  const logInitial = chain.logInitial.map((v, k) =>
    start === undefined || start[k] === true ? v : Number.NEGATIVE_INFINITY,
  )
  const logEmission = chain.logEmission.map((row, t) => {
    const here = positions?.[t]
    return row.map((v, k) => {
      if (t === T - 1 && end !== undefined && end[k] !== true) return Number.NEGATIVE_INFINITY
      return here === undefined || here.includes(k) ? v : Number.NEGATIVE_INFINITY
    })
  })
  return { logInitial, logTransition, logEmission }
}

/**
 * Constrained Viterbi: the highest-scoring path that satisfies the constraints (forbidden moves, allowed first and last
 * states, allowed states per position), so a decoder over a tagging scheme cannot emit an invalid sequence.
 *
 * @param chain - The chain potentials.
 * @param constraints - The allowed moves.
 * @param options - Tracer (as {@link viterbi}).
 * @returns The path and its log potential.
 * @throws OmaiError with code `value` when no path satisfies the constraints.
 * @concept viterbi
 * @index function Viterbi under constraints: forbidden transitions, allowed start, end and per-position states.
 * @example
 * ```ts
 * import { constrainedViterbi } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0], logTransition: [[0, 0], [0, 0]], logEmission: [[0, 2], [3, 0]] }
 * constrainedViterbi(chain, { transitions: [[true, true], [false, true]] }).path // => [0, 0]
 * ```
 */
export function constrainedViterbi(
  chain: ChainModel,
  constraints: ChainConstraints,
  options: Omit<ChainOptions, 'method'> = {},
): { readonly path: number[]; readonly logProbability: number } {
  return viterbi(constrainChain(chain, constraints), options)
}

/**
 * Constrained posterior decoding (maximum expected accuracy under constraints): the feasible path that maximises the
 * sum of the posterior marginals of its states, where the posteriors are those of the distribution conditioned on
 * feasibility. It minimises the expected number of wrong states among feasible paths, and unlike
 * {@link posteriorDecode} it can never emit a forbidden move; with no constraints it is posterior decoding.
 *
 * @param chain - The chain potentials.
 * @param constraints - The allowed moves.
 * @returns The path, the constrained posterior marginals `[T][K]` and the expected number of correct states.
 * @throws OmaiError with code `value` when no path satisfies the constraints.
 * @concept forward-backward
 * @index function Maximum-expected-accuracy decoding of a chain under constraints; never an invalid path.
 * @example
 * ```ts
 * import { constrainedPosteriorDecode } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0], logTransition: [[0, 0], [0, 0]], logEmission: [[0, 1], [1, 0]] }
 * constrainedPosteriorDecode(chain, { transitions: [[true, true], [false, true]] }).path // => [0, 1]
 * ```
 */
export function constrainedPosteriorDecode(
  chain: ChainModel,
  constraints: ChainConstraints = {},
): { readonly path: number[]; readonly posteriors: number[][]; readonly expectedCorrect: number } {
  const constrained = constrainChain(chain, constraints)
  const { T, K } = check(constrained, 'constrainedPosteriorDecode')
  if (T === 0) return { path: [], posteriors: [], expectedCorrect: 0 }
  const posteriors = forwardBackward(constrained, { method: 'log', pairwise: false }).posteriors
  // max-sum of the marginals over feasible paths: the same chain with the marginals as scores and the masks as moves
  const zeros = Array.from({ length: K }, () => new Array<number>(K).fill(0))
  const scored = constrainChain(
    { logInitial: new Array<number>(K).fill(0), logTransition: zeros, logEmission: posteriors },
    constraints,
  )
  const best = viterbi(scored)
  return { path: best.path, posteriors, expectedCorrect: best.logProbability }
}

/**
 * Posterior (marginal) decoding: the most probable state at each step on its own, which minimises the expected number
 * of wrong states (and need not be a feasible path).
 *
 * @param chain - The chain potentials.
 * @returns The state of largest posterior at each step.
 * @concept forward-backward
 * @example
 * ```ts
 * import { posteriorDecode } from 'omai-engine/pgm'
 * const chain = { logInitial: [0, 0], logTransition: [[0, 0], [0, 0]], logEmission: [[0, 1], [2, 0]] }
 * posteriorDecode(chain) // => [1, 0]
 * ```
 */
export function posteriorDecode(chain: ChainModel): number[] {
  return forwardBackward(chain, { pairwise: false }).posteriors.map((p) => argmaxOf(p))
}

/**
 * Forward filtering, backward sampling (Carter and Kohn 1994; Fruhwirth-Schnatter 1994): exact joint samples of the
 * state path from p(z | x): draw z_T from the last filtered marginal, then each z_t from the filtered marginal times
 * the transition into the state drawn after it.
 *
 * @param chain - The chain potentials.
 * @param key - The random key.
 * @param n - Number of paths.
 * @returns The sampled paths, `[n][T]`.
 * @concept forward-backward
 * @example
 * ```ts
 * import { backwardSample } from 'omai-engine/pgm'
 * import { key } from 'omai-engine/random'
 * const chain = { logInitial: [0, -Infinity], logTransition: [[-Infinity, 0], [0, -Infinity]], logEmission: [[0, 0], [0, 0], [0, 0]] }
 * backwardSample(chain, key(0), 2) // => [[0, 1, 0], [0, 1, 0]]
 * ```
 */
export function backwardSample(chain: ChainModel, key: Key, n: number): number[][] {
  const { T, K, transitionAt } = check(chain, 'backwardSample')
  // the log filter: the draws are the same as ever, and the weights stay finite for large CRF potentials
  const { filtered } = forwardFilter(chain, { method: 'log' })
  return Array.from({ length: n }, (_, s) => {
    const u = uniform(foldIn(key, s), [Math.max(T, 1)]).data
    const path = new Array<number>(T)
    // Draw from log weights (normalised by log-sum-exp, so large CRF potentials cannot overflow).
    const draw = (logw: readonly number[], v: number): number => {
      const z = logSumExpOf(logw)
      let acc = 0
      for (let k = 0; k < K; k++) {
        acc += Math.exp((logw[k] ?? Number.NEGATIVE_INFINITY) - z)
        if (v < acc) return k
      }
      return K - 1
    }
    if (T === 0) return path
    path[T - 1] = draw((filtered[T - 1] ?? []).map(Math.log), u[T - 1] ?? 0)
    for (let t = T - 2; t >= 0; t--) {
      const A = transitionAt(t)
      const nextState = path[t + 1] ?? 0
      const logw = (filtered[t] ?? []).map((p, i) => Math.log(p) + (A[i]?.[nextState] ?? Number.NEGATIVE_INFINITY))
      path[t] = draw(logw, u[t] ?? 0)
    }
    return path
  })
}

/** Where a stepped forward-backward run is: see {@link forwardBackwardAlgorithm}. */
export interface ForwardBackwardState {
  /** The position the last step computed; null before the first. */
  readonly t: number | null
  /** The filtered marginals p(z_t | x_{1..t}) of the positions passed going forward, `[t][K]`. */
  readonly forward: readonly (readonly number[])[]
  /** The normaliser of each forward message. */
  readonly scales: readonly number[]
  /** log p(x_{1..t}) of what the forward pass has read. */
  readonly logLikelihood: number
  /** The backward messages from the last position computed to the end, earliest first. */
  readonly backward: readonly (readonly number[])[]
  /** p(z_t | x) for the same positions; all of them when the run has completed. */
  readonly posteriors: readonly (readonly number[])[]
}

/** What {@link forwardBackwardAlgorithm} writes. */
export interface ForwardBackwardChannels {
  readonly time: CountSteps
  readonly logLikelihood: RealSteps
  readonly forward: TensorSteps<'float64'>
  readonly backward: TensorSteps<'float64'>
  readonly posterior: TensorSteps<'float64'>
}

/**
 * The channels of {@link forwardBackwardAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { forwardBackwardChannels } from 'omai-engine/pgm'
 * Object.keys(forwardBackwardChannels) // => ['time', 'logLikelihood', 'forward', 'backward', 'posterior']
 * ```
 */
export const forwardBackwardChannels: ChannelTable<ForwardBackwardChannels> = {
  time: stepChannels.integer('the position of the chain the step computed'),
  logLikelihood: stepChannels.real('log likelihood of what the forward pass has read', 'higher'),
  forward: stepChannels.float64('the filtered marginal p(z_t | x up to t) of the position', 'states'),
  backward: stepChannels.float64('the scaled backward message of the position', 'states'),
  posterior: stepChannels.float64('the smoothed marginal p(z_t | x) of the position', 'states'),
}

/**
 * Forward-backward one position per step: the forward pass from the first position to the last, then the backward pass
 * from the last to the first, where each position's posterior appears. The final state holds what
 * {@link forwardBackward} returns by its scaled recursions, number for number.
 *
 * @param chain - The chain potentials.
 * @returns The algorithm: 2 T steps for a chain of T positions.
 * @throws OmaiError with code `shape` for potentials that do not fit, and `value` (from a step) for impossible observations.
 * @concept forward-backward
 * @index algorithm Forward-backward on a chain, one position per step.
 * @example
 * ```ts
 * import { forwardBackward, forwardBackwardAlgorithm } from 'omai-engine/pgm'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const chain = { logInitial: [0, 0], logTransition: [[-0.1, -2], [-2, -0.1]], logEmission: [[0, -1], [-1, 0], [0, -1]] }
 * const run = runAlgorithm(forwardBackwardAlgorithm(chain), { maxSteps: 10 })
 * run.steps // => 6
 * run.state.posteriors.join() === forwardBackward(chain).posteriors.join() // => true
 * ```
 */
export function forwardBackwardAlgorithm(
  chain: ChainModel,
): Algorithm<ForwardBackwardState, keyof ForwardBackwardChannels> {
  const { T, K, transitionAt } = check(chain, 'forwardBackwardAlgorithm')
  const emissionAt = (t: number): { values: number[]; shift: number } => shifted(chain.logEmission[t] ?? [])
  const ahead = (s: ForwardBackwardState): ForwardBackwardState => {
    const t = s.forward.length
    const e = emissionAt(t)
    const A = t === 0 ? undefined : exponentiatedTransition(transitionAt(t - 1))
    const init = t === 0 ? shifted(chain.logInitial) : undefined
    const a = init === undefined ? advanced(s.forward[t - 1] ?? [], A?.values, K) : [...init.values]
    for (let k = 0; k < K; k++) a[k] = (a[k] ?? 0) * (e.values[k] ?? 0)
    const c = normaliseRow(a)
    // The terms in the order forwardBackward adds them, so the sum is the same to the last bit.
    const logLikelihood = (init?.shift ?? s.logLikelihood) + (Math.log(c) + e.shift + (A?.shift ?? 0))
    return { ...s, t, forward: [...s.forward, a], scales: [...s.scales, c], logLikelihood }
  }
  const back = (s: ForwardBackwardState): ForwardBackwardState => {
    const t = T - 1 - s.backward.length
    const b =
      t === T - 1
        ? toFlat(ones([K]))
        : receded(
            s.backward[0] ?? [],
            exponentiatedTransition(transitionAt(t)).values,
            emissionAt(t + 1).values,
            s.scales[t + 1] ?? 1,
            K,
          )
    const posterior = (s.forward[t] ?? []).map((v, k) => v * (b[k] ?? 0))
    return { ...s, t, backward: [b, ...s.backward], posteriors: [posterior, ...s.posteriors] }
  }
  return {
    name: 'forward-backward',
    config: { T, K },
    schema: channels({
      metrics: {
        time: { description: forwardBackwardChannels.time.description },
        logLikelihood: {
          description: forwardBackwardChannels.logLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
      },
      tensors: {
        forward: { role: 'state', description: forwardBackwardChannels.forward.description, shape: [K] },
        backward: { role: 'state', description: forwardBackwardChannels.backward.description, shape: [K] },
        posterior: { role: 'output', description: forwardBackwardChannels.posterior.description, shape: [K] },
      },
    }),
    init: () => ({ t: null, forward: [], scales: [], logLikelihood: 0, backward: [], posteriors: [] }),
    step: (s) => (s.forward.length < T ? ahead(s) : back(s)),
    done: (s) => (s.backward.length === T ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${T} positions smoothed` : undefined),
    observe: (s): ObservationOf<ForwardBackwardChannels> => {
      if (s.t === null) return {}
      const metrics = { time: s.t, logLikelihood: s.logLikelihood }
      if (s.backward.length === 0)
        return { metrics, tensors: { forward: { role: 'state', value: s.forward[s.t] ?? [], shape: [K] } } }
      return {
        metrics,
        tensors: {
          backward: { role: 'state', value: s.backward[0] ?? [], shape: [K] },
          posterior: { role: 'output', value: s.posteriors[0] ?? [], shape: [K] },
        },
      }
    },
  }
}

/** Where a stepped Viterbi run is: see {@link chainViterbiAlgorithm}. */
export interface ChainViterbiState {
  /** The position the last step worked on; null before the first. */
  readonly t: number | null
  /** The best log score of a path ending in each state, at the last position read going forward. */
  readonly score: readonly number[]
  /** `pointers[t - 1][j]`: the state before `j` on the best path into `j` at position t. */
  readonly pointers: readonly (readonly number[])[]
  /** The most probable path from the last position traced back to the end; the whole path when the run has completed. */
  readonly path: readonly number[]
  /** log p(x, z) of that path, known once the forward pass ends. */
  readonly logProbability: number | null
}

/** What {@link chainViterbiAlgorithm} writes. */
export interface ChainViterbiChannels {
  readonly time: CountSteps
  readonly score: TensorSteps<'float64'>
  readonly pointer: TensorSteps<'int32'>
  readonly logProbability: RealSteps
  readonly state: CountSteps
}

/**
 * The channels of {@link chainViterbiAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { chainViterbiChannels } from 'omai-engine/pgm'
 * Object.keys(chainViterbiChannels) // => ['time', 'score', 'pointer', 'logProbability', 'state']
 * ```
 */
export const chainViterbiChannels: ChannelTable<ChainViterbiChannels> = {
  time: stepChannels.integer('the position of the chain the step worked on'),
  score: stepChannels.float64('the best log score of a path ending in each state at the position', 'states'),
  pointer: stepChannels.int32('the state before each state on its best path', 'states'),
  logProbability: stepChannels.real('log probability of the most probable path', 'higher'),
  state: stepChannels.integer('the state the trace back chose at the position'),
}

/**
 * Viterbi one position per step: the max-product pass forward, with the back-pointers, then the trace back from the last
 * position, one state of the path at a time. The final state holds the path and log probability of {@link viterbi}.
 *
 * @param chain - The chain potentials.
 * @returns The algorithm: 2 T steps for a chain of T positions.
 * @throws OmaiError with code `shape` for potentials that do not fit, and `value` (from a step) when every path has
 *   probability zero.
 * @concept viterbi
 * @index algorithm Viterbi decoding of a chain, one position per step.
 * @example
 * ```ts
 * import { chainViterbiAlgorithm } from 'omai-engine/pgm'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const chain = { logInitial: [0, -1], logTransition: [[-0.1, -2], [-2, -0.1]], logEmission: [[0, -3], [-3, 0], [-3, 0]] }
 * runAlgorithm(chainViterbiAlgorithm(chain), { maxSteps: 10 }).state.path // => [0, 1, 1]
 * ```
 */
export function chainViterbiAlgorithm(chain: ChainModel): Algorithm<ChainViterbiState, keyof ChainViterbiChannels> {
  const { T, K, transitionAt } = check(chain, 'chainViterbiAlgorithm')
  const best = (score: readonly number[]): number => {
    const logProbability = score[argmaxOf(score)] ?? Number.NEGATIVE_INFINITY
    if (logProbability === Number.NEGATIVE_INFINITY)
      throw new OmaiError('value', 'viterbi: every path has zero probability')
    return logProbability
  }
  const ahead = (s: ChainViterbiState, t: number): ChainViterbiState => {
    const read =
      t === 0
        ? { next: chain.logInitial.map((l, k) => l + (chain.logEmission[0]?.[k] ?? 0)), pointer: undefined }
        : bestInto(s.score, transitionAt(t - 1), chain.logEmission[t], K)
    return {
      ...s,
      t,
      score: read.next,
      pointers: read.pointer === undefined ? s.pointers : [...s.pointers, read.pointer],
      logProbability: t === T - 1 ? best(read.next) : null,
    }
  }
  const traceBack = (s: ChainViterbiState): ChainViterbiState => {
    const t = T - 1 - s.path.length
    const state = t === T - 1 ? argmaxOf(s.score) : (s.pointers[t]?.[s.path[0] ?? 0] ?? 0)
    return { ...s, t, path: [state, ...s.path] }
  }
  return {
    name: 'chain-viterbi',
    config: { T, K },
    schema: channels({
      metrics: {
        time: { description: chainViterbiChannels.time.description },
        logProbability: {
          description: chainViterbiChannels.logProbability.description,
          direction: 'higher',
          quantity: 'objective',
        },
        state: { description: chainViterbiChannels.state.description },
      },
      tensors: {
        score: { role: 'state', description: chainViterbiChannels.score.description, shape: [K] },
        pointer: { role: 'state', description: chainViterbiChannels.pointer.description, shape: [K] },
      },
    }),
    init: () => ({ t: null, score: [], pointers: [], path: [], logProbability: null }),
    // The forward pass is over once the log probability is known.
    step: (s) => (s.logProbability === null ? ahead(s, s.t === null ? 0 : s.t + 1) : traceBack(s)),
    done: (s) => (s.path.length === T ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the path over all ${T} positions traced back` : undefined),
    observe: (s): ObservationOf<ChainViterbiChannels> => {
      if (s.t === null) return {}
      if (s.path.length > 0) return { metrics: { time: s.t, state: s.path[0] ?? 0 } }
      const pointer = s.t === 0 ? undefined : s.pointers[s.t - 1]
      return {
        metrics: { time: s.t, ...(s.logProbability === null ? {} : { logProbability: s.logProbability }) },
        tensors: {
          score: { role: 'state', value: s.score, shape: [K] },
          ...(pointer === undefined
            ? {}
            : { pointer: { role: 'state' as const, value: tensor([...pointer], { dtype: 'int32' }), shape: [K] } }),
        },
      }
    },
  }
}
